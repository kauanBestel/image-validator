from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .modules.rod_count import RodCountConfig
from .modules.rod_presence import RodPresenceConfig
from .modules.yolo_count import YoloCountConfig


@dataclass
class SourceConfig:
    type: str            # "file" | "camera"
    path: str | None = None   # type=file
    index: int = 0            # type=camera (indice da webcam)


@dataclass
class CameraConfig:
    id: str
    role: str
    source: SourceConfig
    modules: list[str]
    # Overrides de parametros por camera (ex.: expected_count diferente por angulo).
    # Mesclado sobre inspections[modulo] no build. Ver merged_module_params().
    module_params: dict = field(default_factory=dict)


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
        module_names, module_params = _parse_modules(c.get("modules", []))
        cameras.append(
            CameraConfig(
                id=c["id"],
                role=c.get("role", ""),
                source=SourceConfig(
                    type=src["type"],
                    path=src.get("path"),
                    index=src.get("index", 0),
                ),
                modules=module_names,
                module_params=module_params,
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


def _parse_modules(items: list) -> tuple[list[str], dict]:
    """Aceita cada modulo como string (usa o bloco global) ou como mapa
    {name, params} para sobrepor parametros so daquela camera.

    Ex.:
        modules:
          - rod_presence                 # string
          - name: yolo_count             # mapa com override
            params: {expected_count: 8}
    """
    names: list[str] = []
    params: dict[str, dict] = {}
    for item in items:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            name = item.get("name")
            if not name:
                raise ValueError(f"item de 'modules' sem 'name': {item!r}")
            names.append(name)
            if item.get("params"):
                params[name] = item["params"]
        else:
            raise ValueError(f"item de 'modules' invalido: {item!r}")
    return names, params


def merged_module_params(station: "StationConfig", cam: CameraConfig, name: str) -> dict:
    """Params efetivos de um modulo numa camera: bloco global + override da camera."""
    return {**station.inspections.get(name, {}), **cam.module_params.get(name, {})}


def build_rod_presence_config(raw: dict) -> RodPresenceConfig:
    """Converte o dict cru do YAML no dataclass do modulo de presenca."""
    ref = raw.get("reference_dir")
    if not ref:
        raise ValueError("rod_presence requer 'reference_dir' em inspections")
    return RodPresenceConfig(reference_dir=ref)


def build_yolo_count_config(raw: dict) -> YoloCountConfig:
    """Converte o dict cru (global + override da camera) no dataclass do modulo YOLO."""
    model_path = raw.get("model_path")
    if not model_path:
        raise ValueError("yolo_count requer 'model_path' (caminho do .onnx) em inspections")
    if "expected_count" not in raw:
        raise ValueError(
            "yolo_count requer 'expected_count' — defina por camera em modules[].params"
        )
    return YoloCountConfig(
        model_path=model_path,
        expected_count=int(raw["expected_count"]),
        class_names=list(raw.get("class_names", ["Haste1", "Peca-inteira"])),
        conf=float(raw.get("conf", 0.25)),
        iou=float(raw.get("iou", 0.45)),
        imgsz=int(raw.get("imgsz", 640)),
        haste_class=raw.get("haste_class", "Haste1"),
        whole_class=raw.get("whole_class", "Peca-inteira"),
        require_whole=bool(raw.get("require_whole", True)),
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
