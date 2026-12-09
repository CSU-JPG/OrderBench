"""CLIP, LPIPS and SSIM against a manifest's chronological fifth frames."""
from pathlib import Path
import math

from ..data import index_records, resolve_image
from ..io import content_digest, file_digest


def pad_to_max_size(img1, img2):
    from PIL import Image
    w, h = max(img1.width,img2.width), max(img1.height,img2.height)
    result = []
    for im in (img1,img2):
        padded = Image.new('RGB',(w,h),(0,0,0))
        padded.paste(im,((w-im.width)//2,(h-im.height)//2))
        result.append(padded)
    return result


class ImageMetrics:
    def __init__(self, device='cpu', clip_model='ViT-B/32', lpips_net='vgg', lpips_range='legacy-0-1'):
        import torch
        import clip
        import lpips
        if lpips_range not in ('legacy-0-1','standard-minus1-1'):
            raise ValueError('Unknown LPIPS input convention')
        self.torch, self.device, self.lpips_range = torch, device, lpips_range
        self.clip, self.preprocess = clip.load(clip_model, device=device)
        self.clip.eval()
        self.lpips = lpips.LPIPS(net=lpips_net).to(device).eval()

    def compute(self, img1, img2):
        import numpy as np
        from skimage.metrics import structural_similarity
        t = self.torch
        with t.inference_mode():
            a = self.clip.encode_image(self.preprocess(img1).unsqueeze(0).to(self.device))
            b = self.clip.encode_image(self.preprocess(img2).unsqueeze(0).to(self.device))
            cosine = ((a/a.norm(dim=-1,keepdim=True)) @ (b/b.norm(dim=-1,keepdim=True)).T).item()
        a,b = pad_to_max_size(img1,img2)
        if min(a.size) < 32:
            raise ValueError('Images must be at least 32 pixels in each dimension for LPIPS')
        a,b = np.array(a).astype(np.float32)/255.0, np.array(b).astype(np.float32)/255.0
        ta = t.from_numpy(a).permute(2,0,1).unsqueeze(0).to(self.device)
        tb = t.from_numpy(b).permute(2,0,1).unsqueeze(0).to(self.device)
        if self.lpips_range == 'standard-minus1-1':
            ta,tb = ta*2-1,tb*2-1
        with t.inference_mode():
            distance = self.lpips(ta,tb).item()
        similarity = structural_similarity(a,b,channel_axis=2,data_range=1.0)
        return {'CLIP':float(cosine),'LPIPS':float(distance),'SSIM':float(similarity)}


def evaluate_images(records, predictions, image_root, generated_root, metric):
    from PIL import Image
    from statistics import mean
    truths, preds = index_records(records), index_records(predictions)
    if set(preds)-set(truths):
        raise ValueError('Generated-image manifest has unknown IDs')
    rows=[]
    for sid,item in truths.items():
        row={'id':sid,'success':False}
        try:
            selected=item.get('selected_images',[])
            if (not isinstance(selected,list) or len(selected)!=5
                    or not all(isinstance(x,str) and x for x in selected) or len(set(selected))!=5):
                raise ValueError('Exactly five chronological selected_images are required')
            prediction=preds.get(sid,{})
            if prediction.get('source_record_sha256') and prediction['source_record_sha256']!=content_digest(item):
                raise ValueError('Generated image belongs to a different source record/domain')
            if prediction.get('success') is False:
                raise ValueError('Generation was marked failed')
            path=prediction.get('generated_image')
            if not path:
                raise ValueError('Missing generated_image mapping')
            ref=resolve_image(image_root,selected[4]); gen=resolve_image(generated_root,path)
            if prediction.get('image_sha256') and prediction['image_sha256']!=file_digest(gen):
                raise ValueError('Generated image content differs from the recorded digest')
            with Image.open(ref) as a, Image.open(gen) as b:
                values=metric.compute(b.convert('RGB'),a.convert('RGB'))
            if any(type(values.get(k)) not in (float,int) or not math.isfinite(values[k])
                   for k in ('CLIP','LPIPS','SSIM')):
                raise ValueError('Image metrics returned missing or nonfinite scores')
            row.update(values)
            row['success']=True
        except (ValueError,OSError) as exc:
            row['error']=str(exc)
        rows.append(row)
    valid=[r for r in rows if r['success']]
    return {'total':len(rows),'evaluated':len(valid),'missing_or_failed':len(rows)-len(valid),
            'unverified_source_mappings':sum(not preds.get(sid,{}).get('source_record_sha256') for sid in truths if sid in preds),
            'mean':{k:mean(r[k] for r in valid) if valid else None for k in ('CLIP','LPIPS','SSIM')},
            'per_sample':rows}
