from __future__ import annotations

import cv2
import numpy as np

from inspector.acquisition.base import Frame
from inspector.modules.rod_count import RodCountConfig, RodCountModule


def _make(n_rods: int, w: int = 640, h: int = 480) -> np.ndarray:
    img = np.full((h, w, 3), 230, np.uint8)
    if n_rods > 0:
        xs = np.linspace(90, w - 90, n_rods)
        for x in xs:
            xi = int(x)
            cv2.rectangle(img, (xi - 9, 80), (xi + 9, h - 80), (40, 40, 40), -1)
    return img


def _module(expected: int = 4) -> RodCountModule:
    return RodCountModule(RodCountConfig(expected_count=expected, min_area=200))


def test_counts_expected_rods():
    frame = Frame(image=_make(4), camera_id="cam1", source_id="t.png")
    result = _module(4).inspect(frame)
    assert result.value == 4
    assert result.passed


def test_detects_missing_rod():
    frame = Frame(image=_make(3), camera_id="cam1", source_id="t.png")
    result = _module(4).inspect(frame)
    assert result.value == 3
    assert not result.passed
    assert "!=" in result.reason


def test_detects_extra_rod():
    frame = Frame(image=_make(5), camera_id="cam1", source_id="t.png")
    result = _module(4).inspect(frame)
    assert result.value == 5
    assert not result.passed
