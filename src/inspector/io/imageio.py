from __future__ import annotations

"""Leitura/escrita de imagens tolerante a caminhos com acentos (Windows).

cv2.imread/cv2.imwrite falham silenciosamente em caminhos nao-ASCII no
Windows (ex.: uma categoria "Peça-A" criada pela HMI). np.fromfile/imdecode
e imencode/tofile nao tem essa limitacao — use estes helpers em todo lugar
que toca imagem em disco.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Como cv2.imread (None em falha), mas aguenta acentos no caminho."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path: str | Path, image: np.ndarray) -> bool:
    """Como cv2.imwrite (bool de sucesso), mas aguenta acentos no caminho."""
    p = Path(path)
    try:
        ok, buf = cv2.imencode(p.suffix or ".png", image)
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        buf.tofile(str(p))
    except OSError:
        return False
    return True
