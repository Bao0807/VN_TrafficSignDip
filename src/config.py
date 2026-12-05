"""Centralized configuration and QCVN 41:2019/BGTVT metadata loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline_config.yaml"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "configs" / "vn_signs_metadata.json"


@dataclass(frozen=True)
class SignClassMeta:
    """Metadata for a single Vietnamese traffic sign class under QCVN 41:2019."""

    id: int
    slug: str
    code: str
    name_vi: str
    name_en: str
    group: str
    is_directional: bool
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "slug": self.slug,
            "code": self.code,
            "name_vi": self.name_vi,
            "name_en": self.name_en,
            "group": self.group,
            "is_directional": self.is_directional,
            "description": self.description,
        }


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML pipeline configuration."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_sign_metadata(
    metadata_path: Path | None = None,
) -> tuple[dict[int, SignClassMeta], dict[str, dict[str, str]]]:
    """Load QCVN class metadata keyed by integer class id, plus group styles."""
    path = metadata_path or DEFAULT_METADATA_PATH
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    classes_by_id: dict[int, SignClassMeta] = {}
    for item in raw["classes"]:
        meta = SignClassMeta(
            id=int(item["id"]),
            slug=str(item["slug"]),
            code=str(item["code"]),
            name_vi=str(item["name_vi"]),
            name_en=str(item["name_en"]),
            group=str(item["group"]),
            is_directional=bool(item["is_directional"]),
            description=str(item["description"]),
        )
        classes_by_id[meta.id] = meta

    return classes_by_id, raw["groups"]


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
