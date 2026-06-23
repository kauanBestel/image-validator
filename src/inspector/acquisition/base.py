from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator, Optional

import numpy as np


@dataclass
class Frame:
    """Uma imagem capturada de uma camera, com metadados de rastreabilidade."""

    image: np.ndarray
    camera_id: str
    source_id: str  # nome do arquivo ou id do frame da camera
    timestamp: datetime = field(default_factory=datetime.now)


class FrameSource(ABC):
    """Fonte de frames de uma camera.

    O resto do pipeline depende apenas desta interface, nunca de uma camera
    concreta. Assim trocamos `FileFrameSource` por `GenICamFrameSource` quando
    o hardware chegar, sem tocar na inspecao.
    """

    def __init__(self, camera_id: str):
        self.camera_id = camera_id

    def open(self) -> None:  # noqa: D401 - hook opcional
        """Prepara a fonte (abrir camera, listar arquivos...). Default: no-op."""

    def close(self) -> None:
        """Libera recursos. Default: no-op."""

    @abstractmethod
    def frames(self) -> Iterator[Frame]:
        """Itera os frames disponiveis. Cada frame = um disparo de captura.

        Modelo batch (CLI): consome a fonte inteira de uma vez.
        """

    @abstractmethod
    def capture(self) -> Optional[Frame]:
        """Captura UM frame sob demanda (modelo event-driven da HMI).

        E o que o botao 'Capturar' aciona. Numa camera real dispara o hardware;
        numa pasta, devolve a proxima imagem. None se nao houver frame.
        """

    def __enter__(self) -> "FrameSource":
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
