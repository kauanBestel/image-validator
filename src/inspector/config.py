from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .modules.rod_count import RodCountConfig


@dataclass
class SourceConfig:
    type: str
    path: str | None = None


@dataclass
class CameraConfig:
    id: str
    role: str
    source: SourceConfig
    modules: list[str]


@dataclass
class StationConfig:
    station_id: str
    cameras: list[CameraConfig]
    inspections: dict  # nome do modulo -> dict cru de parametros
    output_dir: str = "output"
    save_ok: bool = False


def load_config(path: str | Path) -> StationConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    cameras = []
    for c in data.get("cameras", []):
        src = c["source"]
        cameras.append(
            CameraConfig(
                id=c["id"],
                role=c.get("role", ""),
                source=SourceConfig(type=src["type"], path=src.get("path")),
                modules=c.get("modules", []),
            )
        )

    station = data.get("station", {})
    output = data.get("output", {})
    return StationConfig(
        station_id=station.get("id", "station"),
        cameras=cameras,
        inspections=data.get("inspections", {}),
        output_dir=output.get("dir", "output"),
        save_ok=output.get("save_ok", False),
    )


def build_rod_count_config(raw: dict) -> RodCountConfig:
    """Converte o dict cru do YAML no dataclass tipado do modulo."""
    thr = raw.get("threshold", {})
    blob = raw.get("blob", {})
    roi = raw.get("roi")
    return RodCountConfig(
        expected_count=raw.get("expected_count", 4),
        roi=tuple(roi) if roi else None,
        threshold_method=thr.get("method", "otsu"),
        fixed_value=thr.get("fixed_value", 127),
        invert=thr.get("invert", True),
        blur_ksize=raw.get("blur_ksize", 5),
        morph_ksize=raw.get("morph_ksize", 3),
        min_area=blob.get("min_area", 200),
        max_area=blob.get("max_area", 1_000_000),
    )
