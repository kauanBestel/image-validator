from __future__ import annotations

from dataclasses import dataclass

from ..acquisition.base import Frame
from ..detection.roi_presence import ROIPresenceDetector
from .base import Annotation, InspectionModule, ModuleResult


@dataclass
class RodPresenceConfig:
    """Parametros do modulo de presenca de hastes.

    A "verdade" (golden + posicoes/thresholds das hastes) vive no diretorio de
    referencia (golden + rois.json), editavel pelo editor de ROIs — nao no YAML.
    """

    reference_dir: str


class RodPresenceModule(InspectionModule):
    """Verifica presenca de hastes por ROI contra uma referencia golden.

    Alinha o frame a referencia (ORB+RANSAC) e mede densidade de bordas em cada
    ROI. NOK se o alinhamento falhar OU se qualquer haste estiver ausente.
    Substitui a contagem por blob (rod_count) onde a peca e complexa.
    """

    name = "rod_presence"

    def __init__(self, cfg: RodPresenceConfig):
        self.cfg = cfg
        self.detector = ROIPresenceDetector()
        # Carga tolerante: se a pasta ainda nao tem golden/rois.json (categoria
        # recem-criada, ou peca sem calibrar), o modulo nao quebra a estacao —
        # fica "sem referencia" e devolve NOK com motivo claro ate o operador
        # configurar as ROIs. Permite trocar de peca ao vivo pela HMI.
        try:
            self.detector.load(cfg.reference_dir)
        except Exception as exc:  # noqa: BLE001 — qualquer falha de carga vira "sem referencia"
            self.load_error = str(exc)
        else:
            self.load_error = None

    def inspect(self, frame: Frame) -> ModuleResult:
        if not self.detector.is_ready():
            return ModuleResult(
                module=self.name,
                camera_id=frame.camera_id,
                passed=False,
                value="sem referencia",
                expected="?",
                reason=(
                    "peca sem ROIs configuradas — use 'Configurar ROIs' para marcar "
                    "as hastes sobre a imagem golden"
                ),
                overlay=frame.image,
            )

        result = self.detector.detect(frame.image)
        total = len(self.detector.rois)

        if not result.aligned_ok:
            # Degradacao graciosa: nao da pra inspecionar -> NOK, nunca OK.
            return ModuleResult(
                module=self.name,
                camera_id=frame.camera_id,
                passed=False,
                value="alinhamento falhou",
                expected=total,
                reason="alinhamento com a referencia falhou (reposicione a peca / verifique iluminacao)",
                overlay=frame.image,
            )

        missing = result.missing
        present_count = len(result.present)
        passed = len(missing) == 0
        reason = (
            ""
            if passed
            else "hastes ausentes: " + ", ".join(sorted(c.roi.id for c in missing))
        )

        annotations = [
            Annotation(
                box=(c.roi.x, c.roi.y, c.roi.w, c.roi.h),
                color=(0, 200, 0) if c.present else (0, 0, 255),
                label=(c.roi.id if c.present else f"{c.roi.id} AUSENTE"),
            )
            for c in result.checks
        ]

        return ModuleResult(
            module=self.name,
            camera_id=frame.camera_id,
            passed=passed,
            value=f"{present_count}/{total}",
            expected=f"{total}/{total}",
            reason=reason,
            annotations=annotations,
            overlay=result.aligned,  # anotacoes estao em coords do frame alinhado
        )
