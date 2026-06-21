from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..acquisition.base import Frame
from .base import Annotation, InspectionModule, ModuleResult


@dataclass
class RodCountConfig:
    """Parametros do modulo de contagem de hastes (visao classica)."""

    expected_count: int = 4
    roi: tuple[int, int, int, int] | None = None  # x, y, w, h
    threshold_method: str = "otsu"  # "otsu" | "fixed"
    fixed_value: int = 127
    invert: bool = True  # backlight: hastes escuras -> brancas no binario
    blur_ksize: int = 5
    morph_ksize: int = 3
    min_area: int = 200
    max_area: int = 1_000_000


class RodCountModule(InspectionModule):
    """Conta hastes via ROI + threshold (Otsu) + contagem de blobs.

    Deterministico e explicavel: ideal onde a feature e bem definida
    (silhueta no backlight). NOK quando a contagem difere do esperado.
    """

    name = "rod_count"

    def __init__(self, cfg: RodCountConfig):
        self.cfg = cfg

    def inspect(self, frame: Frame) -> ModuleResult:
        cfg = self.cfg
        img = frame.image

        # 1) Recorta a ROI (offset para devolver caixas no frame inteiro).
        ox, oy = 0, 0
        roi_img = img
        if cfg.roi:
            x, y, w, h = cfg.roi
            ox, oy = x, y
            roi_img = img[y : y + h, x : x + w]

        # 2) Escala de cinza + suavizacao.
        gray = (
            cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
            if roi_img.ndim == 3
            else roi_img
        )
        if cfg.blur_ksize and cfg.blur_ksize >= 3:
            k = cfg.blur_ksize | 1  # forca impar
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        # 3) Binarizacao.
        thr_type = cv2.THRESH_BINARY_INV if cfg.invert else cv2.THRESH_BINARY
        if cfg.threshold_method == "otsu":
            _, binary = cv2.threshold(gray, 0, 255, thr_type | cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, cfg.fixed_value, 255, thr_type)

        # 4) Abertura morfologica para remover respingos de ruido.
        if cfg.morph_ksize and cfg.morph_ksize >= 3:
            k = cfg.morph_ksize | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # 5) Contornos -> filtra por area -> conta.
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes: list[tuple[int, int, int, int]] = []
        for c in contours:
            area = cv2.contourArea(c)
            if cfg.min_area <= area <= cfg.max_area:
                bx, by, bw, bh = cv2.boundingRect(c)
                boxes.append((bx + ox, by + oy, bw, bh))

        count = len(boxes)
        passed = count == cfg.expected_count
        reason = (
            ""
            if passed
            else f"contagem de hastes {count} != esperado {cfg.expected_count}"
        )

        annotations: list[Annotation] = []
        if cfg.roi:
            annotations.append(
                Annotation(box=cfg.roi, color=(255, 200, 0), label="ROI")
            )
        box_color = (0, 200, 0) if passed else (0, 0, 255)
        for b in boxes:
            annotations.append(Annotation(box=b, color=box_color))

        return ModuleResult(
            module=self.name,
            camera_id=frame.camera_id,
            passed=passed,
            value=count,
            expected=cfg.expected_count,
            reason=reason,
            annotations=annotations,
        )
