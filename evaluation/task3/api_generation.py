"""Describe the next frame with a vision API and render the description with an image API."""

import base64
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import quote, urlsplit

from orderbench.backends import to_openai
from orderbench.data import resolve_image
from orderbench.io import content_digest, read_json


PROMPT = Path(__file__).parent / "prompts" / "api-description.json"
SOURCE_PROMPT_HASHES = {
    "template": "f61164756e5b1b00bcfbb845b2f94ab2a76305e726dcf0562ae24a5056fe837f",
    "system": "a24498f67ea1ea1a710ffc9501ad62454c37bdffd22e92d22569fef9c9af725d",
}


def add_api_arguments(parser):
    parser.add_argument("--image-model", help="Image rendering model or deployment ID")
    parser.add_argument("--base-url", help="OpenAI-compatible vision endpoint (or OPENAI_BASE_URL)")
    parser.add_argument("--image-base-url", help="Image service endpoint (or ORDERBENCH_IMAGE_BASE_URL)")
    parser.add_argument("--image-provider", choices=("dashscope", "openai"), default="dashscope")
    parser.add_argument("--image-size", help="WIDTHxHEIGHT; default uses the reference script's aspect-ratio buckets")
    parser.add_argument("--timeout", type=float, default=120, help="Per-request timeout in seconds")


def api_prompt(context):
    return read_json(PROMPT)["template"].format(context=context.strip())


def _endpoints(args):
    vision = args.base_url or os.environ.get("OPENAI_BASE_URL")
    image = args.image_base_url or os.environ.get("ORDERBENCH_IMAGE_BASE_URL")
    if args.image_provider == "openai":
        image = image or vision
    else:
        image = image or os.environ.get("DASHSCOPE_HTTP_BASE_URL") or "https://dashscope.aliyuncs.com/api/v1"
    return vision, image


def api_config(args):
    if not args.model or not args.model.strip():
        raise ValueError("--model must name the vision model for Task 3 API generation")
    if not args.image_model or not args.image_model.strip():
        raise ValueError("--image-model must name the image rendering model")
    if args.image_size is not None and not re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", args.image_size):
        raise ValueError("--image-size must be WIDTHxHEIGHT using positive integers")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be positive and finite")
    asset = read_json(PROMPT)
    for field, expected in SOURCE_PROMPT_HASHES.items():
        if sha256(asset[field].encode()).hexdigest() != expected:
            raise ValueError("Task 3 description prompt differs from the original " + field)
    vision, image = _endpoints(args)
    return {
        "vision_model": args.model, "image_model": args.image_model, "image_provider": args.image_provider,
        "image_size": args.image_size, "api_description_prompt_sha256": content_digest(asset),
        "vision_endpoint_sha256": sha256((vision or "https://api.openai.com/v1").encode()).hexdigest(),
        "image_endpoint_sha256": sha256((image or "https://api.openai.com/v1").encode()).hexdigest(),
    }


def _source_size(width, height):
    # Source toImage_qwen.py: each threshold belongs to the lower bucket.
    ratio = width / height
    for threshold, size in ((1.7, "1664x928"), (1.3, "1472x1140"), (0.9, "1024x1024"), (0.7, "1140x1472")):
        if ratio > threshold:
            return size
    return "928x1664"


def prepare_api_job(job, item, image_root, args):
    size = args.image_size
    if size is None:
        from PIL import Image

        # The source renderer selects an output aspect ratio from the target's
        # header. No target pixels or target path are sent to either model.
        try:
            with Image.open(resolve_image(image_root, item["selected_images"][4])) as target:
                size = _source_size(*target.size)
        except OSError as exc:
            raise ValueError("Cannot read target dimensions for " + item["id"] + "; supply --image-size to set the rendering size") from exc
    return dict(job, generation_size=size)


def _image_output(result, timeout):
    from PIL import Image

    get = result.get if isinstance(result, Mapping) else lambda key: getattr(result, key, None)
    encoded = get("b64_json")
    if encoded:
        data = base64.b64decode(encoded, validate=True)
    else:
        url = get("url")
        if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"}:
            raise ValueError("Image renderer returned neither base64 data nor an HTTP(S) image URL")
        import httpx

        response = httpx.get(url, follow_redirects=True, timeout=timeout)
        response.raise_for_status()
        data = response.content
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def _dashscope_images(endpoint, key, model, description, size, timeout):
    """Submit and poll the asynchronous DashScope text-to-image HTTP API."""
    import httpx

    headers = {"Authorization": "Bearer " + key}
    body = {"model": model, "input": {"prompt": description},
            "parameters": {"n": 1, "size": size.replace("x", "*")}}
    with httpx.Client(base_url=endpoint.rstrip("/") + "/", headers=headers, timeout=timeout) as client:
        response = client.post("services/aigc/text2image/image-synthesis",
                               headers={"X-DashScope-Async": "enable"}, json=body)
        response.raise_for_status()
        output = response.json()["output"]
        task_id = output["task_id"]
        deadline = time.monotonic() + timeout
        while output.get("task_status") in {"PENDING", "RUNNING", None}:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Image rendering timed out for task " + task_id)
            response = client.get("tasks/" + quote(task_id, safe=""), timeout=remaining)
            response.raise_for_status()
            output = response.json()["output"]
            if output.get("task_status") in {"PENDING", "RUNNING"}:
                time.sleep(min(2, max(0, deadline - time.monotonic())))
            elif not output.get("task_status"):
                raise ValueError("Image renderer returned no task status")
        if output.get("task_status") != "SUCCEEDED":
            raise ValueError(f"Image rendering {output.get('task_status')}: {output.get('code', 'unknown error')}")
        return output.get("results", [])


class TwoStageAPI:
    def __init__(self, args):
        from openai import OpenAI

        api_config(args)
        self.args = args
        vision_url, self.image_url = _endpoints(args)
        vision_key = os.environ.get("OPENAI_API_KEY")
        if not vision_key:
            raise ValueError("Set OPENAI_API_KEY for the vision endpoint")
        self.vision = OpenAI(api_key=vision_key, base_url=vision_url, timeout=args.timeout)
        self.image_key = os.environ.get("ORDERBENCH_IMAGE_API_KEY")
        if args.image_provider == "dashscope":
            self.image_key = self.image_key or os.environ.get("DASHSCOPE_API_KEY")
            if not self.image_key:
                raise ValueError("Set DASHSCOPE_API_KEY or ORDERBENCH_IMAGE_API_KEY for the renderer")
        else:
            # Only reuse a vision credential when both models share an endpoint.
            if (self.image_url or "").rstrip("/") == (vision_url or "").rstrip("/"):
                self.image_key = self.image_key or vision_key
            if not self.image_key:
                raise ValueError("Set ORDERBENCH_IMAGE_API_KEY for the separate rendering endpoint")
            image_client = OpenAI(api_key=self.image_key, base_url=self.image_url, timeout=args.timeout)
            self.render = image_client.images.generate

    def generate(self, job):
        paths = job["reference_image_paths"]
        if len(paths) != 4:
            raise ValueError("The description stage requires four chronological images")
        prompt = read_json(PROMPT)
        blocks = [{"type": "text", "text": prompt["template"].format(context=job["context"].strip())}]
        blocks.extend({"type":"image", "image":p} for p in paths)
        messages = to_openai([
            {"role":"system", "content":prompt["system"]},
            {"role":"user", "content":blocks},
        ])
        first = self.vision.chat.completions.create(model=self.args.model, messages=messages)
        description = first.choices[0].message.content
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Vision model returned an empty next-frame description")
        description = description.strip()
        size = job["generation_size"]
        if self.args.image_provider == "dashscope":
            items = _dashscope_images(self.image_url, self.image_key, self.args.image_model,
                                      description, size, self.args.timeout)
        else:
            response = self.render(model=self.args.image_model, prompt=description, n=1, size=size)
            items = response.data
        if not items or len(items) != 1:
            raise ValueError("Image renderer must return one generated image")
        return {
            "image": _image_output(items[0], self.args.timeout), "image_count": 1,
            "predicted_description": description, "requested_size": size,
        }
