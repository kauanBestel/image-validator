"""Roda o detector YOLOv8 (ONNX) numa imagem avulsa, sem abrir a HMI.

Valida que o modelo carrega e detecta: imprime a contagem por classe e salva a
imagem anotada em output/. Usa os parametros de config/station.yaml (bloco
inspections.yolo_count), entao reflete o que a estacao vai enxergar.

Uso (a partir da raiz do projeto):
    python scripts/yolo_smoke.py <imagem> [-c config/station.yaml] [-o saida.png]

Precisa de onnxruntime (pip install -e .[yolo]) e de um modelo treinado em
models/yolo/ — ver docs/treino_yolo.md.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inspector.config import build_yolo_count_config, load_config  # noqa: E402
from inspector.detection.yolo_count import YoloCountDetector  # noqa: E402
from inspector.io.imageio import imread, imwrite  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test do detector YOLOv8 (ONNX).")
    parser.add_argument("image", help="imagem a inspecionar")
    parser.add_argument("-c", "--config", default="config/station.yaml", help="caminho do YAML")
    parser.add_argument("-o", "--output", default=None, help="imagem anotada de saida")
    args = parser.parse_args(argv)

    img = imread(args.image)
    if img is None:
        print(f"[erro] nao consegui abrir a imagem: {args.image}")
        return 1

    cfg = load_config(args.config)
    raw = cfg.inspections.get("yolo_count", {})
    # expected_count e por camera; aqui e so smoke test, entao usa 0 se ausente.
    raw = {"expected_count": 0, **raw}
    ycfg = build_yolo_count_config(raw)

    detector = YoloCountDetector(
        model_path=ycfg.model_path, conf=ycfg.conf, iou=ycfg.iou,
        imgsz=ycfg.imgsz, class_names=ycfg.class_names,
    )
    try:
        detector.load()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}")
        return 2

    detections = detector.detect(img)
    counts = Counter(d.class_name for d in detections)
    print(f"deteccoes: {len(detections)}")
    for name in ycfg.class_names:
        print(f"  {name}: {counts.get(name, 0)}")

    out_path = args.output or str(Path("output") / (Path(args.image).stem + "_yolo.png"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    imwrite(out_path, detector.annotate(img, detections))
    print(f"imagem anotada salva em: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
