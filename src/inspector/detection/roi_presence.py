from __future__ import annotations

"""Detector de presenca de hastes por ROI (visao classica, sem treino).

Miolo extraido do MVP Valid_Test. Fluxo:
  1. Carrega uma imagem "golden" (peca OK) + ROIs marcadas (uma por haste).
  2. Para cada frame: alinha o frame a referencia via homografia ORB+RANSAC.
     Isso remove a dependencia de pose perfeita (nest) — o algoritmo
     compensa translacao/rotacao/perspectiva ate certo ponto.
  3. Em cada ROI, compara a densidade de bordas (Canny) do frame alinhado
     contra a referencia. Razao baixa = regiao vazia = haste ausente.

Validado sobre a peca real (data/samples/cam1/haste.png) antes da extracao:
presenca/ausencia discriminam com folga e o alinhamento aguenta o brilho.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..io.imageio import imread

CONFIG_FILENAME = "rois.json"
DEFAULT_THRESHOLD = 0.5

# Parametros de alinhamento (mantidos do MVP, ja validados).
_ORB_FEATURES = 2000
_MIN_DESCRIPTORS = 20
_MIN_MATCHES = 20
_MIN_INLIERS = 15
_RANSAC_REPROJ = 5.0
_CANNY_LO, _CANNY_HI = 50, 150


@dataclass
class ROI:
    """Regiao onde uma haste deve aparecer, em coordenadas da imagem golden."""

    id: str
    x: int
    y: int
    w: int
    h: int
    threshold: float = DEFAULT_THRESHOLD

    @classmethod
    def from_dict(cls, d: dict) -> "ROI":
        return cls(
            id=d["id"],
            x=int(d["x"]),
            y=int(d["y"]),
            w=int(d["w"]),
            h=int(d["h"]),
            threshold=float(d.get("threshold", DEFAULT_THRESHOLD)),
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "threshold": round(self.threshold, 2),
        }


@dataclass
class ROICheck:
    """Resultado da checagem de uma ROI num frame."""

    roi: ROI
    present: bool
    score: float  # razao bordas_frame / bordas_ref (cap em 2.0)


@dataclass
class DetectionResult:
    """Resultado do detector para um frame."""

    aligned_ok: bool
    aligned: Optional[np.ndarray]
    checks: list[ROICheck] = field(default_factory=list)
    # Homografia frame -> referencia usada no alinhamento (None se falhou).
    homography: Optional[np.ndarray] = None

    @property
    def missing(self) -> list[ROICheck]:
        return [c for c in self.checks if not c.present]

    @property
    def present(self) -> list[ROICheck]:
        return [c for c in self.checks if c.present]

    @property
    def all_ok(self) -> bool:
        return self.aligned_ok and len(self.missing) == 0

    def roi_quads_in_frame(self) -> Optional[dict[str, np.ndarray]]:
        """Cantos de cada ROI projetados de volta nas coordenadas do FRAME
        ORIGINAL (via homografia inversa), id -> array (4, 2).

        Permite desenhar as ROIs sobre a imagem crua da camera em vez de
        exibir o frame warpado (que ganha bordas pretas e 'distorce' quando a
        pose difere da golden). None se nao ha homografia ou nao for invertivel.
        """
        if self.homography is None:
            return None
        try:
            h_inv = np.linalg.inv(self.homography)
        except np.linalg.LinAlgError:
            return None
        quads: dict[str, np.ndarray] = {}
        for c in self.checks:
            r = c.roi
            pts = np.float32(
                [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]]
            ).reshape(-1, 1, 2)
            quads[r.id] = (
                cv2.perspectiveTransform(pts, h_inv).reshape(4, 2).astype(int)
            )
        return quads


# ---------- Persistencia de ROIs (golden + rois.json) ----------


def config_path(reference_dir: str | Path) -> Path:
    return Path(reference_dir) / CONFIG_FILENAME


def has_config(reference_dir: str | Path) -> bool:
    return config_path(reference_dir).exists()


def load_rois(reference_dir: str | Path) -> tuple[str, list[ROI]]:
    """Le rois.json. Retorna (nome_da_imagem_golden, lista de ROI)."""
    data = json.loads(config_path(reference_dir).read_text(encoding="utf-8"))
    ref_name = data.get("reference_image")
    if not ref_name:
        raise ValueError("campo 'reference_image' ausente no rois.json")
    rois = [ROI.from_dict(r) for r in data.get("rois", [])]
    return ref_name, rois


def save_rois(reference_dir: str | Path, reference_image: str, rois: list[ROI]) -> None:
    cfg = config_path(reference_dir)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    data = {"reference_image": reference_image, "rois": [r.to_dict() for r in rois]}
    cfg.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class ROIPresenceDetector:
    """Detecta hastes ausentes comparando cada frame a uma referencia golden."""

    def __init__(self) -> None:
        self.reference: Optional[np.ndarray] = None
        self.reference_name: Optional[str] = None
        self.reference_dir: Optional[str] = None
        self.rois: list[ROI] = []

        self._orb = cv2.ORB_create(nfeatures=_ORB_FEATURES)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._ref_kp = None
        self._ref_des = None
        self._ref_edges: dict[str, int] = {}  # id da ROI -> contagem de bordas

    # ---------- Carga ----------

    def load(self, reference_dir: str | Path) -> None:
        """Carrega golden + ROIs do diretorio. Levanta excecao em caso de erro."""
        ref_dir = Path(reference_dir)
        ref_name, rois = load_rois(ref_dir)
        if not rois:
            raise ValueError("nenhuma ROI definida no rois.json")

        img_path = ref_dir / ref_name
        img = imread(img_path)
        if img is None:
            raise FileNotFoundError(f"golden nao encontrada/decodificavel: {img_path}")

        self.reference = img
        self.reference_name = ref_name
        self.reference_dir = str(ref_dir)
        self.rois = rois
        self._precompute()

    def load_arrays(self, reference: np.ndarray, rois: list[ROI]) -> None:
        """Carrega direto de arrays (util para testes, sem tocar disco)."""
        self.reference = reference
        self.reference_name = None
        self.reference_dir = None
        self.rois = rois
        self._precompute()

    def is_ready(self) -> bool:
        return self.reference is not None and len(self.rois) > 0

    def _precompute(self) -> None:
        gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
        self._ref_kp, self._ref_des = self._orb.detectAndCompute(gray, None)
        self._ref_edges = {}
        for roi in self.rois:
            crop = self.reference[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), _CANNY_LO, _CANNY_HI)
            self._ref_edges[roi.id] = int(np.count_nonzero(edges))

    # ---------- Alinhamento ----------

    def align(self, frame: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Alinha o frame ao espaco da referencia. Retorna (frame_alinhado,
        homografia frame->ref), ou None se nao alinhar com confianca."""
        if self._ref_des is None or len(self._ref_des) < _MIN_DESCRIPTORS:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self._orb.detectAndCompute(gray, None)
        if des is None or len(des) < _MIN_DESCRIPTORS:
            return None

        try:
            matches = self._matcher.match(self._ref_des, des)
        except cv2.error:
            return None
        if len(matches) < _MIN_MATCHES:
            return None

        matches = sorted(matches, key=lambda m: m.distance)
        good = matches[: max(80, len(matches) // 2)]
        src = np.float32([self._ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        # Homografia frame -> referencia.
        H, mask = cv2.findHomography(dst, src, cv2.RANSAC, _RANSAC_REPROJ)
        if H is None:
            return None
        if mask is not None and int(mask.sum()) < _MIN_INLIERS:
            return None

        h, w = self.reference.shape[:2]
        return cv2.warpPerspective(frame, H, (w, h)), H

    # ---------- Checagem por ROI ----------

    def _check_roi(self, aligned: np.ndarray, roi: ROI) -> ROICheck:
        region = aligned[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
        ref_count = self._ref_edges.get(roi.id, 0)
        if region.size == 0 or ref_count == 0:
            # Sem dados para comparar: assume presente (nao inventa defeito).
            return ROICheck(roi=roi, present=True, score=1.0)

        edges = cv2.Canny(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), _CANNY_LO, _CANNY_HI)
        ratio = int(np.count_nonzero(edges)) / ref_count
        return ROICheck(roi=roi, present=ratio >= roi.threshold, score=float(min(ratio, 2.0)))

    # ---------- API principal ----------

    def detect(self, frame: np.ndarray) -> DetectionResult:
        if not self.is_ready():
            raise RuntimeError("detector sem referencia/ROIs carregadas")

        res = self.align(frame)
        if res is None:
            return DetectionResult(aligned_ok=False, aligned=None, checks=[])

        aligned, homography = res
        checks = [self._check_roi(aligned, roi) for roi in self.rois]
        return DetectionResult(
            aligned_ok=True, aligned=aligned, checks=checks, homography=homography
        )

    # ---------- Render ----------

    def annotate(self, result: DetectionResult, base: Optional[np.ndarray] = None) -> np.ndarray:
        """Desenha as ROIs (verde=presente, vermelho=ausente) sobre o frame alinhado."""
        if base is None:
            base = result.aligned if result.aligned is not None else np.zeros((480, 640, 3), np.uint8)
        img = base.copy()
        for c in result.checks:
            roi = c.roi
            p1 = (roi.x, roi.y)
            p2 = (roi.x + roi.w, roi.y + roi.h)
            color = (0, 200, 0) if c.present else (0, 0, 255)
            thickness = 2 if c.present else 3
            cv2.rectangle(img, p1, p2, color, thickness)
            tag = roi.id if c.present else f"{roi.id} AUSENTE"
            label = f"{tag} {c.score:.2f}/{roi.threshold:.2f}"
            cv2.putText(
                img, label, (roi.x, max(roi.y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
        return img

    def render_defect(self, result: DetectionResult) -> np.ndarray:
        """Imagem limpa de evidencia: so as ROIs ausentes em vermelho."""
        img = result.aligned.copy()
        for c in result.missing:
            roi = c.roi
            cv2.rectangle(img, (roi.x, roi.y), (roi.x + roi.w, roi.y + roi.h), (0, 0, 255), 3)
            cv2.putText(
                img, f"{roi.id} AUSENTE", (roi.x, max(roi.y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
            )
        return img
