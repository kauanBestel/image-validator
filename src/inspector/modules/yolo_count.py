from __future__ import annotations

from dataclasses import dataclass, field

from ..acquisition.base import Frame
from ..detection.yolo_count import Detection, YoloCountDetector
from .base import Annotation, InspectionModule, ModuleResult


@dataclass
class YoloCountConfig:
    """Parametros do modulo de contagem de hastes por YOLOv8 (inferencia ONNX).

    O 'expected_count' e por camera (cada angulo enxerga um numero de hastes),
    entao vem do bloco de params da camera no station.yaml.
    """

    model_path: str
    expected_count: int
    class_names: list[str] = field(default_factory=lambda: ["Haste1", "Peca-inteira"])
    conf: float = 0.25
    iou: float = 0.45
    imgsz: int = 640
    haste_class: str = "Haste1"
    whole_class: str = "Peca-inteira"
    require_whole: bool = True


class YoloCountModule(InspectionModule):
    """Conta hastes com YOLOv8 e decide OK/NOK.

    OK <=> detectou exatamente 'expected_count' hastes E (se require_whole)
    pelo menos uma 'Peca-inteira'. Vies conservador da estacao: qualquer
    divergencia -> NOK. Se onnxruntime/modelo faltar, degrada gracioso (NOK
    com motivo claro) em vez de derrubar a estacao.
    """

    name = "yolo_count"

    def __init__(self, cfg: YoloCountConfig):
        self.cfg = cfg
        self.detector = YoloCountDetector(
            model_path=cfg.model_path,
            conf=cfg.conf,
            iou=cfg.iou,
            imgsz=cfg.imgsz,
            class_names=cfg.class_names,
        )
        try:
            self.detector.load()
        except Exception as exc:  # noqa: BLE001 — falha de carga vira "modelo indisponivel"
            self.load_error = str(exc)
        else:
            self.load_error = None

    def inspect(self, frame: Frame) -> ModuleResult:
        expected = self.cfg.expected_count

        if not self.detector.is_ready():
            return ModuleResult(
                module=self.name,
                camera_id=frame.camera_id,
                passed=False,
                value="modelo indisponivel",
                expected=expected,
                reason=f"modelo YOLO indisponivel: {self.load_error}",
                overlay=frame.image,
            )

        detections = self.detector.detect(frame.image)
        hastes = [d for d in detections if d.class_name == self.cfg.haste_class]
        whole = [d for d in detections if d.class_name == self.cfg.whole_class]
        n_haste = len(hastes)

        count_ok = n_haste == expected
        whole_ok = (not self.cfg.require_whole) or len(whole) >= 1
        passed = count_ok and whole_ok

        reasons = []
        if not count_ok:
            reasons.append(f"esperava {expected} hastes, detectou {n_haste}")
        if not whole_ok:
            reasons.append("peca inteira nao detectada")
        reason = "; ".join(reasons)

        # Caixas em coords do frame original (YOLO nao alinha) — a HMI/log
        # desenham a partir daqui, sem precisar de overlay.
        annotations = [
            Annotation(
                box=d.box,
                color=(0, 200, 0) if d.class_name == self.cfg.haste_class else (255, 128, 0),
                label=f"{d.class_name} {d.conf:.2f}",
            )
            for d in detections
        ]

        return ModuleResult(
            module=self.name,
            camera_id=frame.camera_id,
            passed=passed,
            value=f"{n_haste}/{expected}",
            expected=f"{expected}/{expected}",
            reason=reason,
            annotations=annotations,
        )
