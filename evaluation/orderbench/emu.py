"""Original infer_task3.py four-image flow using an external Emu3.5 checkout.

Copyright 2025 BAAI. and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
Adapted for configurable paths, strict input handling and structured artifacts.
"""
from pathlib import Path
import random
import sys
from types import SimpleNamespace

from .future import build_source_prompts


class EmuBackend:
    def __init__(self,args,asset):
        repo=Path(args.emu_repo).resolve()
        existing=sys.modules.get('src')
        if existing is not None:
            locations=[Path(p).resolve() for p in getattr(existing,'__path__',[])]
            if repo/'src' not in locations:raise ValueError('Another src package is already loaded; use a clean Emu environment')
        sys.path.insert(0,str(repo))
        import torch
        from src.utils.model_utils import build_emu3p5
        from src.utils.generation_utils import generate, multimodal_decode
        from src.utils.input_utils import build_image
        from src.utils.painting_utils import ProtoWriter
        self.torch=torch; self.generate_tokens=generate; self.decode=multimodal_decode
        self.build_image=build_image;self.proto_class=ProtoWriter;self.asset=asset
        self.cfg=SimpleNamespace(**asset['config'])
        self.model,self.tokenizer,self.vq_model=build_emu3p5(
            args.model,args.text_tokenizer or str(repo/'src/tokenizer_emu3_ibq'),args.vision_tokenizer,
            vq_type='ibq',model_device=args.device_map,vq_device=args.vq_device)
        self.cfg.special_token_ids={k:self.tokenizer.encode(v)[0] for k,v in self.cfg.special_tokens.items()}

    def generate(self,job):
        from PIL import Image
        if len(job['reference_image_paths'])!=4:raise ValueError('Exactly four input images are required')
        if job['seed'] is not None:
            random.seed(job['seed']);self.torch.manual_seed(job['seed'])
            if self.torch.cuda.is_available():self.torch.cuda.manual_seed_all(job['seed'])
        self.torch.cuda.empty_cache()
        writer=self.proto_class();writer.clear();writer.extend([['question',job['context']]])
        images=[]
        for path in job['reference_image_paths']:
            with Image.open(path) as im:images.append(im.convert('RGB'))
        image_tokens=''
        for im in images:
            image_tokens+=self.build_image(im,self.cfg,self.tokenizer,self.vq_model)
            writer.extend([['reference_image',im]])
        prompt,unc=build_source_prompts(self.asset,job['context'],image_tokens)
        input_ids=self.tokenizer.encode(prompt,return_tensors='pt',add_special_tokens=False).to(self.model.device)
        unconditional_ids=self.tokenizer.encode(unc,return_tensors='pt',add_special_tokens=False).to(self.model.device)
        if input_ids[0,0]!=self.cfg.special_token_ids['BOS']:
            bos=self.torch.tensor([[self.cfg.special_token_ids['BOS']]],device=input_ids.device)
            input_ids=self.torch.cat([bos,input_ids],dim=1)
        last=None;count=0
        # Original four-reference-image path uses force_same_image_size=False.
        for tokens in self.generate_tokens(self.cfg,self.model,self.tokenizer,input_ids,unconditional_ids,None,False):
            decoded=self.tokenizer.decode(tokens,skip_special_tokens=False)
            for key,value in self.decode(decoded,self.tokenizer,self.vq_model):
                if key=='image':last=value;count+=1
                writer.extend([[key,value]])
        if last is None:raise ValueError('Emu did not generate a fifth-frame image')
        return {'image':last,'image_count':count,'proto_writer':writer}
