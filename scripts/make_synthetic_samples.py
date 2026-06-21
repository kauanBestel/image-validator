"""Gera imagens sinteticas estilo backlight para ver o pipeline rodando
ANTES de plugar as imagens reais. Fundo claro + hastes escuras verticais.

Uso:
    python scripts/make_synthetic_samples.py
Depois:
    inspector            # ou: python -m inspector.main
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT = Path("data/samples/cam1")


def make(n_rods: int, w: int = 640, h: int = 480, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), 230, np.uint8)  # backlight: fundo claro
    noise = rng.normal(0, 4, (h, w, 3))
    img = np.clip(base.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)

    margin = 90
    if n_rods > 0:
        xs = np.linspace(margin, w - margin, n_rods)
        for x in xs:
            xi = int(x)
            cv2.rectangle(img, (xi - 9, 80), (xi + 9, h - 80), (40, 40, 40), -1)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    expected = 4

    for i in range(3):  # pecas boas
        cv2.imwrite(str(OUT / f"ok_{i + 1}.png"), make(expected, seed=i))
    cv2.imwrite(str(OUT / "nok_falta_haste.png"), make(expected - 1, seed=10))
    cv2.imwrite(str(OUT / "nok_haste_extra.png"), make(expected + 1, seed=11))

    print(f"Amostras sinteticas geradas em {OUT}/ (3 OK, 2 NOK).")


if __name__ == "__main__":
    main()
