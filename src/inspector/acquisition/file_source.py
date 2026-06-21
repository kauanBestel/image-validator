from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2

from .base import Frame, FrameSource

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class FileFrameSource(FrameSource):
    """Le frames de uma pasta de imagens.

    Stand-in para uma camera real: permite desenvolver e validar todo o
    pipeline com fotos estaticas antes do hardware existir. Cada arquivo
    (em ordem) equivale a uma captura.
    """

    def __init__(self, camera_id: str, path: str | Path):
        super().__init__(camera_id)
        self.path = Path(path)
        self._files: list[Path] = []

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(
                f"Pasta de amostras nao encontrada para '{self.camera_id}': {self.path}"
            )
        self._files = sorted(
            p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )

    def frames(self) -> Iterator[Frame]:
        for p in self._files:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue  # arquivo corrompido / nao-imagem: pula
            yield Frame(image=img, camera_id=self.camera_id, source_id=p.name)
