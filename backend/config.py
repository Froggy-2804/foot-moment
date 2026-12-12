import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class Siglip2Config(_ConfigModel):
    repo_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    device: Literal["auto", "cpu", "cuda"]
    batch_size: int = Field(ge=1)

    @property
    def checkpoint(self) -> str:
        return f"{self.repo_id}@{self.revision}"


class BM25Config(_ConfigModel):
    k1: float = Field(ge=0, le=100)
    b: float = Field(ge=0, le=1)


class FusionConfig(_ConfigModel):
    rank_offset: int = Field(ge=0, le=1000)


class AppConfig(_ConfigModel):
    siglip2: Siglip2Config
    bm25: BM25Config
    fusion: FusionConfig


def load_config(path: Path | None = None) -> AppConfig:
    if path is None:
        path = Path(os.environ.get("FOOT_MOMENT_CONFIG") or _CONFIG_PATH)
    try:
        return AppConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as error:
        raise ValueError(f"Invalid configuration in {path}: {error}") from error
