from __future__ import annotations

import numpy as np
import pytest

from inspector.acquisition.base import Frame
from inspector.detection.yolo_count import Detection, decode_output
from inspector.modules.yolo_count import YoloCountConfig, YoloCountModule


# ---------- decode_output (pos-processamento puro, sem modelo) ----------


def _synthetic_output(channels_first: bool) -> np.ndarray:
    """Saida YOLOv8 sintetica com 2 classes e 3 caixas.

    box0: classe 0 conf 0.9 | box1: ruido conf 0.2 | box2: classe 1 conf 0.8.
    """
    # colunas: cx, cy, w, h, score_cls0, score_cls1
    boxes = np.array(
        [
            [100, 100, 20, 40, 0.9, 0.1],
            [200, 200, 10, 10, 0.1, 0.2],
            [300, 150, 30, 30, 0.2, 0.8],
        ],
        dtype=np.float32,
    )
    arr = boxes if channels_first is False else boxes.T  # (N,6) ou (6,N)
    return arr[None]  # adiciona a dimensao de batch


def test_decode_filters_by_conf_channels_first():
    out = _synthetic_output(channels_first=True)  # (1, 6, 3)
    boxes, confs, class_ids = decode_output(out, num_classes=2, conf_thres=0.5)
    assert len(boxes) == 2                        # a caixa de ruido (0.2) some
    assert class_ids.tolist() == [0, 1]
    assert confs[0] == pytest.approx(0.9)
    assert confs[1] == pytest.approx(0.8)
    assert boxes[0].tolist() == [100, 100, 20, 40]


def test_decode_handles_boxes_first_layout():
    out = _synthetic_output(channels_first=False)  # (1, 3, 6)
    boxes, confs, class_ids = decode_output(out, num_classes=2, conf_thres=0.5)
    assert len(boxes) == 2
    assert class_ids.tolist() == [0, 1]


def test_decode_empty_when_all_below_conf():
    out = _synthetic_output(channels_first=True)
    boxes, confs, class_ids = decode_output(out, num_classes=2, conf_thres=0.95)
    assert len(boxes) == 0


# ---------- Logica OK/NOK do modulo (detector fake, sem onnxruntime) ----------


class _FakeDetector:
    """Detector de mentira: devolve deteccoes fixas, sem tocar em ONNX."""

    def __init__(self, detections: list[Detection]):
        self._dets = detections

    def is_ready(self) -> bool:
        return True

    def detect(self, _bgr) -> list[Detection]:
        return self._dets


def _module(expected: int, detections: list[Detection], require_whole: bool = True) -> YoloCountModule:
    cfg = YoloCountConfig(
        model_path="models/yolo/inexistente.onnx",  # load() falha; injetamos o fake
        expected_count=expected,
        require_whole=require_whole,
    )
    mod = YoloCountModule(cfg)          # load() degrada gracioso (modelo ausente)
    mod.detector = _FakeDetector(detections)
    return mod


def _haste(i: int = 0) -> Detection:
    return Detection(class_id=0, class_name="Haste1", conf=0.9, box=(i * 10, 0, 8, 8))


def _peca() -> Detection:
    return Detection(class_id=1, class_name="Peca-inteira", conf=0.9, box=(0, 0, 100, 200))


def _frame() -> Frame:
    return Frame(image=np.zeros((64, 64, 3), np.uint8), camera_id="cam1", source_id="t")


def test_ok_when_count_matches_and_peca_present():
    mod = _module(expected=3, detections=[_haste(0), _haste(1), _haste(2), _peca()])
    res = mod.inspect(_frame())
    assert res.passed
    assert res.value == "3/3"


def test_nok_when_count_wrong():
    mod = _module(expected=3, detections=[_haste(0), _haste(1), _peca()])
    res = mod.inspect(_frame())
    assert not res.passed
    assert "esperava 3" in res.reason and "detectou 2" in res.reason


def test_nok_when_peca_missing():
    mod = _module(expected=2, detections=[_haste(0), _haste(1)])
    res = mod.inspect(_frame())
    assert not res.passed
    assert "peca inteira" in res.reason


def test_ok_ignores_peca_when_not_required():
    mod = _module(expected=2, detections=[_haste(0), _haste(1)], require_whole=False)
    res = mod.inspect(_frame())
    assert res.passed


def test_graceful_nok_when_model_unavailable():
    cfg = YoloCountConfig(model_path="models/yolo/inexistente.onnx", expected_count=2)
    mod = YoloCountModule(cfg)          # sem fake: detector nao carrega
    res = mod.inspect(_frame())
    assert not res.passed
    assert "modelo YOLO indisponivel" in res.reason
