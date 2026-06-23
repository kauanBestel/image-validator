from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..acquisition.base import Frame


@dataclass
class Annotation:
    """Algo a desenhar na imagem para a HMI (diagnostico ao operador)."""

    box: tuple[int, int, int, int]  # x, y, w, h em coordenadas do frame inteiro
    color: tuple[int, int, int] = (0, 255, 0)  # BGR
    label: str = ""


@dataclass
class ModuleResult:
    """Resultado de um modulo para um frame: passou ou nao, e por que."""

    module: str
    camera_id: str
    passed: bool
    value: Any = None       # ex.: contagem detectada
    expected: Any = None    # ex.: contagem esperada
    reason: str = ""        # preenchido quando passed = False
    annotations: list[Annotation] = field(default_factory=list)
    # Base opcional para desenhar as anotacoes desta camera (ex.: frame alinhado).
    # Quando presente, a HMI/log usa esta imagem em vez do frame original.
    overlay: np.ndarray | None = None


class InspectionModule(ABC):
    """Contrato de um modulo de inspecao: recebe um frame, devolve um veredito."""

    name: str = "module"

    @abstractmethod
    def inspect(self, frame: Frame) -> ModuleResult: ...
