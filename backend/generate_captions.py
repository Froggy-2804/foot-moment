import json
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from .index import DATA_DIR, ImageRecord, load_images
from .keyword import load_captions

_REPO_ID = "Salesforce/blip-image-captioning-base"
_REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"
_OUTPUT = DATA_DIR / "captions.jsonl"


def _generate(images: tuple[ImageRecord, ...]) -> Iterator[tuple[str, str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating captions for {len(images)} images with {_REPO_ID} on {device}", flush=True)
    snapshot = snapshot_download(
        _REPO_ID,
        revision=_REVISION,
        max_workers=1,
        allow_patterns=[
            "config.json", "pytorch_model.bin", "preprocessor_config.json",
            "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
        ],
    )
    processor = BlipProcessor.from_pretrained(snapshot, use_fast=False)
    model = BlipForConditionalGeneration.from_pretrained(snapshot).to(device).eval()
    for batch in batched(images, 4):
        with ExitStack() as stack:
            originals = [stack.enter_context(Image.open(image.path)) for image in batch]
            rgb = [image if image.mode == "RGB" else stack.enter_context(image.convert("RGB")) for image in originals]
            inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=32)
        captions = processor.batch_decode(tokens, skip_special_tokens=True)
        for image, caption in zip(batch, captions, strict=True):
            yield image.image_id, caption.strip()


def main() -> None:
    images = load_images()
    with TemporaryDirectory(dir=_OUTPUT.parent) as directory:
        path = Path(directory) / _OUTPUT.name
        with path.open("w", encoding="utf-8", newline="\n") as output:
            for image_id, caption in _generate(images):
                print(json.dumps({"image_id": image_id, "caption_en": caption}, ensure_ascii=False), file=output)
        load_captions(path, [image.image_id for image in images])
        path.replace(_OUTPUT)
    print(f"Wrote {len(images)} captions: {_OUTPUT}")


if __name__ == "__main__":
    main()
