from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from inspector.acquisition.base import Frame
from inspector.detection.roi_presence import ROI, ROIPresenceDetector, load_rois
from inspector.modules.rod_presence import RodPresenceConfig, RodPresenceModule

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_REF = REPO_ROOT / "data" / "reference" / "cam1"


# ---------- Helpers ----------


def _textured_reference(w: int = 640, h: int = 480) -> tuple[np.ndarray, list[ROI]]:
    """Fundo com textura (features p/ ORB) + 'hastes' brilhantes nas ROIs."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    rois = []
    for i, cx in enumerate((120, 260, 400, 520)):
        x, y, bw, bh = cx - 18, 150, 36, 180
        cv2.rectangle(img, (x, y), (x + bw, y + bh), (240, 240, 240), -1)
        cv2.rectangle(img, (x, y), (x + bw, y + bh), (20, 20, 20), 2)
        rois.append(ROI(id=f"haste_{i + 1}", x=x, y=y, w=bw, h=bh, threshold=0.5))
    return img, rois


def _erase(img: np.ndarray, roi: ROI) -> np.ndarray:
    out = img.copy()
    # cor de fundo aproximada (cinza medio) — derruba as bordas da ROI
    out[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w] = 128
    return out


def _warp(img: np.ndarray, d: float = 0.05) -> np.ndarray:
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32(
        [[w * d, h * d * 0.5], [w * (1 - d * 0.3), h * d],
         [w * (1 - d), h * (1 - d * 0.4)], [w * d * 0.5, h * (1 - d)]]
    )
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, H, (w, h), borderValue=(255, 255, 255))


# ---------- Detector (hermetico, sintetico) ----------


def test_all_present_on_reference():
    img, rois = _textured_reference()
    det = ROIPresenceDetector()
    det.load_arrays(img, rois)
    result = det.detect(img)
    assert result.aligned_ok
    assert result.all_ok
    assert len(result.missing) == 0


def test_detects_missing_rod():
    img, rois = _textured_reference()
    det = ROIPresenceDetector()
    det.load_arrays(img, rois)
    result = det.detect(_erase(img, rois[1]))
    missing_ids = [c.roi.id for c in result.missing]
    assert missing_ids == ["haste_2"]


def test_aligns_under_pose_change():
    img, rois = _textured_reference()
    det = ROIPresenceDetector()
    det.load_arrays(img, rois)
    result = det.detect(_warp(img))
    assert result.aligned_ok  # ORB realinhou a pose deslocada
    assert len(result.missing) == 0


# ---------- Modulo (integracao com o contrato InspectionModule) ----------


def test_module_returns_overlay_and_value():
    img, rois = _textured_reference()
    det = ROIPresenceDetector()
    det.load_arrays(img, rois)

    module = RodPresenceModule.__new__(RodPresenceModule)  # sem tocar disco
    module.cfg = RodPresenceConfig(reference_dir="<memoria>")
    module.detector = det

    frame = Frame(image=img, camera_id="cam1", source_id="t.png")
    res = module.inspect(frame)
    assert res.passed
    assert res.value == "4/4"
    assert res.overlay is not None
    assert len(res.annotations) == 4


def test_module_flags_missing_as_nok():
    img, rois = _textured_reference()
    det = ROIPresenceDetector()
    det.load_arrays(img, rois)
    module = RodPresenceModule.__new__(RodPresenceModule)
    module.cfg = RodPresenceConfig(reference_dir="<memoria>")
    module.detector = det

    frame = Frame(image=_erase(img, rois[0]), camera_id="cam1", source_id="t.png")
    res = module.inspect(frame)
    assert not res.passed
    assert "haste_1" in res.reason


# ---------- Smoke test com a referencia real versionada ----------


@pytest.mark.skipif(not (REAL_REF / "rois.json").exists(), reason="referencia real ausente")
def test_real_reference_loads_and_passes_on_golden():
    # O total esperado vem do proprio rois.json — o operador pode adicionar/
    # remover ROIs no editor sem quebrar este teste.
    ref_name, rois = load_rois(REAL_REF)
    module = RodPresenceModule(RodPresenceConfig(reference_dir=str(REAL_REF)))
    golden = cv2.imread(str(REAL_REF / ref_name))
    frame = Frame(image=golden, camera_id="cam1", source_id=ref_name)
    res = module.inspect(frame)
    assert res.passed
    assert res.value == f"{len(rois)}/{len(rois)}"
