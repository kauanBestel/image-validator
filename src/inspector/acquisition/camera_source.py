from __future__ import annotations

from datetime import datetime
from typing import Iterator, Optional

import cv2

from .base import Frame, FrameSource


class CameraFrameSource(FrameSource):
    """Fonte de frames de uma camera USB/webcam via OpenCV (VideoCapture).

    Stand-in honesto da camera industrial: o pipeline so conhece a interface
    `FrameSource`. Quando chegar GenICam (Basler pylon / FLIR Spinnaker), basta
    uma `GenICamFrameSource` com o mesmo contrato — HMI e modulos nao mudam.
    """

    def __init__(self, camera_id: str, index: int = 0, width: int = 1280, height: int = 720):
        super().__init__(camera_id)
        self.index = index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"camera {self.index} indisponivel para '{self.camera_id}'")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def capture(self) -> Optional[Frame]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, img = self._cap.read()
        if not ok or img is None:
            return None
        return Frame(
            image=img,
            camera_id=self.camera_id,
            source_id=datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        )

    def frames(self) -> Iterator[Frame]:
        """Stream continuo (uso em preview). Para na primeira falha de leitura."""
        while True:
            f = self.capture()
            if f is None:
                break
            yield f

    @staticmethod
    def list_available(max_index: int = 5) -> list[int]:
        """Indices de cameras que abrem. Custa abrir/fechar cada uma — uso pontual."""
        found = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found.append(i)
            cap.release()
        return found
