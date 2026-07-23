from __future__ import annotations

import argparse

import cv2

from .acquisition.base import Frame, FrameSource
from .acquisition.camera_source import CameraFrameSource
from .acquisition.file_source import FileFrameSource
from .config import (
    CameraConfig,
    StationConfig,
    build_rod_count_config,
    build_rod_presence_config,
    build_yolo_count_config,
    load_config,
    merged_module_params,
)
from .hmi.display import annotate
from .io.result_logger import ResultLogger
from .modules.base import InspectionModule
from .modules.rod_count import RodCountModule
from .modules.rod_presence import RodPresenceModule
from .modules.yolo_count import YoloCountModule
from .pipeline.state_machine import Part, StationStateMachine


def build_source(cam: CameraConfig) -> FrameSource:
    if cam.source.type == "file":
        return FileFrameSource(cam.id, cam.source.path or "")
    if cam.source.type == "camera":
        return CameraFrameSource(cam.id, index=cam.source.index)
    raise ValueError(f"tipo de fonte desconhecido: {cam.source.type!r}")


def build_module(name: str, raw_cfg: dict) -> InspectionModule:
    if name == "rod_count":
        return RodCountModule(build_rod_count_config(raw_cfg))
    if name == "rod_presence":
        return RodPresenceModule(build_rod_presence_config(raw_cfg))
    if name == "yolo_count":
        return YoloCountModule(build_yolo_count_config(raw_cfg))
    raise ValueError(f"modulo desconhecido: {name!r}")


def run(cfg: StationConfig, show: bool = False) -> dict:
    sources: dict[str, FrameSource] = {}
    modules_by_camera: dict[str, list[InspectionModule]] = {}
    for cam in cfg.cameras:
        sources[cam.id] = build_source(cam)
        modules_by_camera[cam.id] = [
            build_module(m, merged_module_params(cfg, cam, m)) for m in cam.modules
        ]

    sm = StationStateMachine(modules_by_camera)
    logger = ResultLogger(cfg.output_dir, save_ok=cfg.save_ok)

    iterators = {}
    for cam_id, src in sources.items():
        src.open()
        iterators[cam_id] = src.frames()

    total = ok = nok = 0
    part_idx = 0
    while True:
        # Uma "peca" = um frame de cada camera (capturas simultaneas).
        frames: dict[str, Frame] = {}
        for cam_id, it in iterators.items():
            f = next(it, None)
            if f is not None:
                frames[cam_id] = f
        if not frames:
            break

        part_idx += 1
        part = Part(part_id=f"part_{part_idx:04d}", frames=frames)
        decision = sm.process(part)
        annotated = {cid: annotate(fr, decision) for cid, fr in frames.items()}
        logger.log(part.part_id, decision, annotated)

        total += 1
        if decision.ok:
            ok += 1
            print(f"[{part.part_id}] OK")
        else:
            nok += 1
            print(f"[{part.part_id}] NOK | " + "; ".join(decision.reasons))

        if show:
            for cid, img in annotated.items():
                cv2.imshow(f"{part.part_id} - {cid}", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    for src in sources.values():
        src.close()

    print(
        f"\nResumo: {total} pecas | OK={ok} NOK={nok} | "
        f"log e imagens em '{cfg.output_dir}/'"
    )
    return {"total": total, "ok": ok, "nok": nok}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Estacao de inspecao visual de hastes (walking skeleton)."
    )
    parser.add_argument(
        "-c", "--config", default="config/station.yaml", help="caminho do YAML"
    )
    parser.add_argument(
        "--show", action="store_true", help="abre janela por peca (precisa de display)"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run(cfg, show=args.show)


if __name__ == "__main__":
    main()
