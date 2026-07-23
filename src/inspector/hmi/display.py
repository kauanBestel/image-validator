from __future__ import annotations

import cv2
import numpy as np

from ..acquisition.base import Frame
from ..fusion.decision import Decision

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def annotate(frame: Frame, decision: Decision) -> np.ndarray:
    """Desenha caixas dos modulos + faixa OK/NOK + motivos sobre o frame.

    Se algum modulo desta camera fornecer um `overlay` (ex.: frame alinhado),
    ele vira a base do desenho — as anotacoes desse modulo estao nessas coords.
    """
    base = frame.image
    for r in decision.results:
        if r.camera_id == frame.camera_id and r.overlay is not None:
            base = r.overlay
            break
    img = base.copy()

    # Anotacoes dos modulos desta camera.
    for r in decision.results:
        if r.camera_id != frame.camera_id:
            continue
        for a in r.annotations:
            if a.quad is not None:
                pts = np.asarray(a.quad, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], True, a.color, 2)
                lx, ly = int(pts[:, 0, 0].min()), int(pts[:, 0, 1].min())
            else:
                x, y, w, h = a.box
                cv2.rectangle(img, (x, y), (x + w, y + h), a.color, 2)
                lx, ly = x, y
            if a.label:
                cv2.putText(img, a.label, (lx, max(ly - 6, 12)), _FONT, 0.5, a.color, 1)

    # Faixa de veredito.
    color = (0, 160, 0) if decision.ok else (0, 0, 255)
    label = "OK" if decision.ok else "NOK"
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), color, -1)
    cv2.putText(
        img, f"{label}  {frame.source_id}", (10, 28), _FONT, 0.9, (255, 255, 255), 2
    )

    # Motivos de reprovacao.
    y = 64
    for reason in decision.reasons:
        cv2.putText(img, reason, (10, y), _FONT, 0.6, (0, 0, 255), 2)
        y += 26

    return img
