import numpy as np
import torch
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

CAPTION_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class CaptionEncoder:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        snapshot = snapshot_download(
            CAPTION_MODEL_ID,
            revision=_REVISION,
            max_workers=1,
            allow_patterns=[
                "config.json", "model.safetensors", "special_tokens_map.json",
                "tokenizer.json", "tokenizer_config.json", "vocab.txt",
            ],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot)
        self.model = AutoModel.from_pretrained(snapshot, use_safetensors=True).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        hidden = self.model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(1).to(hidden.dtype)
        # Normalizing the masked sum is equivalent to normalizing the masked mean.
        pooled = torch.bmm(mask, hidden).squeeze(1)
        return normalize(pooled, dim=1).cpu().numpy()
