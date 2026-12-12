from contextlib import ExitStack
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoTokenizer, SiglipModel

from .config import Siglip2Config


class Siglip2Encoder:
    def __init__(self, config: Siglip2Config):
        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("siglip2.device is cuda, but PyTorch cannot access CUDA")
        self.device = torch.device(device)
        snapshot = snapshot_download(
            config.repo_id,
            revision=config.revision,
            # Avoid racing the Hub's symlink capability probe on Windows.
            max_workers=1,
            allow_patterns=[
                "config.json", "model.safetensors", "preprocessor_config.json",
                "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
            ],
        )
        self.preprocess = AutoImageProcessor.from_pretrained(snapshot, use_fast=False)
        self.tokenize = AutoTokenizer.from_pretrained(snapshot)
        self.model = SiglipModel.from_pretrained(snapshot, use_safetensors=True).to(self.device).eval()

    @torch.inference_mode()
    def encode_images(self, paths: list[Path]):
        with ExitStack() as stack:
            images = [stack.enter_context(Image.open(path)) for path in paths]
            rgb = [image if image.mode == "RGB" else image.convert("RGB") for image in images]
            batch = self.preprocess(images=rgb, return_tensors="pt").to(self.device)
        vectors = self.model.get_image_features(**batch)
        return normalize(vectors, dim=-1).cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, query: str):
        # Padding to the full context matches the checkpoint's training setup.
        batch = self.tokenize(
            query,
            max_length=self.model.config.text_config.max_position_embeddings,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        vectors = self.model.get_text_features(**batch)
        return normalize(vectors, dim=-1)[0].cpu().numpy()
