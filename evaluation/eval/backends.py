"""Optional inference backends. Imports are lazy to keep data/metrics lightweight."""
import base64
import copy
import mimetypes
import os
from pathlib import Path

from .data import load_records, index_records


class ReplayBackend:
    """Offline replay of recorded raw responses, for parsing and integration checks."""
    def __init__(self, path):
        self.answers = index_records(load_records(path))

    def generate(self, messages, item_id):
        if item_id not in self.answers:
            raise ValueError('No replay response for sample')
        return self.answers[item_id]['model_answer']


def to_openai(messages):
    result = copy.deepcopy(messages)
    for message in result:
        if not isinstance(message['content'], list):
            continue
        for block in message['content']:
            if block['type'] == 'image':
                p = Path(block.pop('image'))
                mime = mimetypes.guess_type(p.name)[0]
                if mime not in ('image/jpeg','image/png','image/webp','image/gif'):
                    raise ValueError('Unsupported image format: ' + p.suffix)
                encoded = base64.b64encode(p.read_bytes()).decode('ascii')
                block['type'] = 'image_url'
                block['image_url'] = {'url': 'data:'+mime+';base64,'+encoded}
    return result


class OpenAIBackend:
    def __init__(self, model, base_url=None, timeout=120, retries=2, decoding='greedy'):
        from openai import OpenAI
        key = os.environ.get('OPENAI_API_KEY')
        if not key:
            raise ValueError('Set OPENAI_API_KEY in the environment')
        if not model:
            raise ValueError('Provide --model (provider model ID)')
        kwargs = dict(api_key=key, timeout=timeout, max_retries=retries)
        if base_url or os.environ.get('OPENAI_BASE_URL'):
            kwargs['base_url'] = base_url or os.environ['OPENAI_BASE_URL']
        self.client = OpenAI(**kwargs)
        self.model = model
        self.decoding = decoding

    def generate(self, messages, item_id):
        settings={'temperature':0,'top_p':1} if self.decoding=='greedy' else {}
        response = self.client.chat.completions.create(
            model=self.model, messages=to_openai(messages), stream=False, **settings)
        return response.choices[0].message.content


class QwenBackend:
    """Original Qwen2.5-VL and Qwen3-VL preprocessing, selected by model config."""
    def __init__(self, model, max_new_tokens=2048, device_map='auto', dtype='auto', attention_implementation=None, decoding='greedy'):
        import torch
        from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        if not model:
            raise ValueError('Provide --model (local directory or Hugging Face model ID)')
        self.torch, self.vision = torch, process_vision_info
        self.family=AutoConfig.from_pretrained(model).model_type
        model_classes={'qwen3_vl':Qwen3VLForConditionalGeneration,'qwen2_5_vl':Qwen2_5_VLForConditionalGeneration}
        if self.family not in model_classes:
            raise ValueError('The qwen backend supports Qwen2.5-VL and Qwen3-VL dense models')
        self.processor = AutoProcessor.from_pretrained(model)
        options = dict(dtype=dtype, device_map=device_map)
        if attention_implementation:
            options['attn_implementation'] = attention_implementation
        self.model = model_classes[self.family].from_pretrained(model, **options).eval()
        self.max_new_tokens = max_new_tokens
        self.decoding=decoding

    def generate(self, messages, item_id):
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if self.family=='qwen3_vl':
            images, videos, video_kwargs = self.vision(messages, image_patch_size=16,
                                                       return_video_kwargs=True, return_video_metadata=True)
            if videos is not None:
                videos, metadata = zip(*videos)
                videos, metadata = list(videos), list(metadata)
            else:
                metadata = None
            inputs = self.processor(text=text, images=images, videos=videos, video_metadata=metadata,
                                    return_tensors='pt', do_resize=False, **video_kwargs).to(self.model.device)
        else:
            images,videos=self.vision(messages)
            inputs=self.processor(text=[text],images=images,videos=videos,padding=True,return_tensors='pt').to(self.model.device)
        settings={'do_sample':False} if self.decoding=='greedy' else {}
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, **settings)
        trimmed = [out[len(inp):] for inp,out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]


def make_backend(args):
    if args.backend == 'custom':
        from .local_adapter import load_adapter
        return load_adapter(args)
    if args.backend == 'replay':
        if not args.replay_file:
            raise ValueError('--replay-file is required for replay')
        return ReplayBackend(args.replay_file)
    if args.backend == 'openai':
        return OpenAIBackend(args.model, args.base_url, args.timeout, args.retries, getattr(args,'decoding','greedy'))
    if args.backend == 'qwen':
        return QwenBackend(args.model, args.max_new_tokens, args.device_map, args.dtype, args.attention_implementation, getattr(args,'decoding','greedy'))
    raise ValueError('Unknown backend')
