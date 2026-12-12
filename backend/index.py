import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INDEX_PATH = DATA_DIR / "siglip2-index.npz"


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    path: Path
    sha256: str
    title: str
    source_url: str
    author: str
    license: str
    license_url: str | None


def load_images(data_dir: Path = DATA_DIR) -> tuple[ImageRecord, ...]:
    data_dir = data_dir.resolve()
    image_dir = data_dir / "images"
    with (data_dir / "manifest.jsonl").open(encoding="utf-8") as manifest:
        rows = [json.loads(line) for line in manifest if line.strip()]
    images = []
    seen = set()
    for row in rows:
        image_id = row["image_id"]
        path = (data_dir / row["path"]).resolve()
        if image_id in seen:
            raise ValueError(f"Duplicate image ID: {image_id}")
        if not path.is_relative_to(image_dir) or not path.is_file():
            raise ValueError(f"Invalid image path for {image_id}: {path}")
        seen.add(image_id)
        images.append(
            ImageRecord(
                image_id, path, row["sha256"], row["title"], row["source_url"],
                row["author"], row["license"], row["license_url"],
            )
        )
    if not images:
        raise ValueError("The image manifest is empty")
    return tuple(sorted(images, key=lambda image: image.image_id))


def _fingerprint(images: tuple[ImageRecord, ...]) -> str:
    identities = [(image.image_id, image.sha256) for image in images]
    return sha256(json.dumps(identities).encode()).hexdigest()


def save_index(
    path: Path,
    images: tuple[ImageRecord, ...],
    embeddings: NDArray[np.float32],
    checkpoint: str,
) -> None:
    np.savez(path, embeddings=embeddings, corpus=_fingerprint(images), model=checkpoint)


@dataclass(frozen=True)
class SearchIndex:
    images: tuple[ImageRecord, ...]
    embeddings: NDArray[np.float32]

    @classmethod
    def load(
        cls, path: Path, images: tuple[ImageRecord, ...], checkpoint: str
    ) -> "SearchIndex":
        if not path.is_file():
            raise FileNotFoundError(f"Missing image index: {path}. Run python -m backend.build_index")
        with np.load(path, allow_pickle=False) as snapshot:
            if snapshot["corpus"].item() != _fingerprint(images) or snapshot["model"].item() != checkpoint:
                raise ValueError("Image index is stale. Run python -m backend.build_index")
            embeddings = snapshot["embeddings"]
        if embeddings.ndim != 2 or embeddings.shape[0] != len(images):
            raise ValueError("Image index has incorrect dimensions. Run python -m backend.build_index")
        return cls(images, embeddings)

    def rank(self, query: NDArray[np.float32], top_k: int) -> list[tuple[ImageRecord, float]]:
        scores = self.embeddings @ query
        # Rows follow image ID order, so stable sorting breaks ties by image ID.
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.images[i], float(scores[i])) for i in order]
