from dataclasses import dataclass
from typing import Literal, get_args

from .config import AppConfig
from .dense_model import CaptionEncoder
from .fusion import reciprocal_rank_fusion
from .index import INDEX_PATH, ImageRecord, SearchIndex
from .keyword import BM25Index
from .siglip2_model import Siglip2Encoder

Method = Literal["cross_modal", "keyword", "dense", "cross_dense"]
METHODS = get_args(Method)


@dataclass(frozen=True)
class Retrieval:
    visual: SearchIndex
    keyword: BM25Index
    dense: SearchIndex
    encoder: Siglip2Encoder
    caption_encoder: CaptionEncoder
    config: AppConfig

    @classmethod
    def load(
        cls, images: tuple[ImageRecord, ...], captions: dict[str, str], config: AppConfig
    ) -> "Retrieval":
        visual = SearchIndex.load(INDEX_PATH, images, config.siglip2.checkpoint)
        encoder = Siglip2Encoder(config.siglip2)
        caption_encoder = CaptionEncoder(encoder.device)
        caption_vectors = caption_encoder.encode([captions[image.image_id] for image in images])
        return cls(visual, BM25Index(captions, config.bm25), SearchIndex(images, caption_vectors), encoder, caption_encoder, config)

    @property
    def device(self) -> str:
        return str(self.encoder.device)

    def rank(self, query: str, method: Method, top_k: int) -> list[tuple[str, float]]:
        if method == "keyword":
            return self.keyword.rank(query, top_k)
        if method == "cross_modal":
            return [(image.image_id, score) for image, score in self._rank_visual(query, top_k)]
        if method == "dense":
            return [(image.image_id, score) for image, score in self._rank_captions(query, top_k)]

        # Fuse before cutting to top_k, so lower-ranked overlap still has a chance.
        depth = len(self.dense.images)

        visual_ids = (image.image_id for image, _ in self._rank_visual(query, depth))
        dense_ids = (image.image_id for image, _ in self._rank_captions(query, depth))
        return reciprocal_rank_fusion(
            (visual_ids, dense_ids),
            top_k,
            rank_offset=self.config.fusion.rank_offset,
        )

    def _rank_visual(self, query: str, top_k: int) -> list[tuple[ImageRecord, float]]:
        return self.visual.rank(self.encoder.encode_text(query), top_k)

    def _rank_captions(self, query: str, top_k: int) -> list[tuple[ImageRecord, float]]:
        return self.dense.rank(self.caption_encoder.encode([query])[0], top_k)
