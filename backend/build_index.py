from hashlib import file_digest

import numpy as np

from .config import load_config
from .index import INDEX_PATH, load_images, save_index
from .siglip2_model import Siglip2Encoder


def main() -> None:
    config = load_config().siglip2
    images = load_images()
    for image in images:
        with image.path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != image.sha256:
                raise ValueError(f"Image {image.image_id} does not match the manifest")

    encoder = Siglip2Encoder(config)
    batch_size = config.batch_size
    batches = [
        encoder.encode_images([image.path for image in images[start:start + batch_size]])
        for start in range(0, len(images), batch_size)
    ]
    save_index(INDEX_PATH, images, np.concatenate(batches), config.checkpoint)
    print(f"Indexed {len(images)} images with {config.repo_id} on {encoder.device}: {INDEX_PATH}")


if __name__ == "__main__":
    main()
