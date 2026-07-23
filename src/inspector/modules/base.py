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
    # Quadrilatero (4, 2) em coords do frame — usado quando a regiao vem de uma
    # projecao (ex.: ROI da referencia mapeada de volta ao frame) e um retangulo
    # alinhado aos eixos nao representa bem. Se presente, o display desenha o
    # poligono em vez de `box` (que vira so o bounding box, ex.: para logs).
    quad: np.ndarray | None = None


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
