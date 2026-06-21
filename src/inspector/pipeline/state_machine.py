from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from ..acquisition.base import Frame
from ..fusion.decision import Decision, fuse
from ..modules.base import InspectionModule, ModuleResult


class State(Enum):
    IDLE = auto()
    CAPTURING = auto()
    ANALYZING = auto()
    DECIDING = auto()
    DONE = auto()
    ERROR = auto()


@dataclass
class Part:
    """Uma peca inspecionada = um frame por camera (capturas simultaneas)."""

    part_id: str
    frames: dict[str, Frame]  # camera_id -> Frame


class StationStateMachine:
    """Maquina de estados da estacao (ver arquitetura_definitiva.md secao 7).

    Ocioso -> Capturando -> Analisando -> Decidindo -> Aprovado/Reprovado.
    Falha de modulo/camera => Erro, e a peca e tratada como NOK
    (degradacao graciosa: nunca aprovar silenciosamente).
    """

    def __init__(self, modules_by_camera: dict[str, list[InspectionModule]]):
        self.modules_by_camera = modules_by_camera
        self.state = State.IDLE

    def process(self, part: Part) -> Decision:
        self.state = State.CAPTURING
        results: list[ModuleResult] = []
        try:
            self.state = State.ANALYZING
            for cam_id, frame in part.frames.items():
                for module in self.modules_by_camera.get(cam_id, []):
                    results.append(module.inspect(frame))

            self.state = State.DECIDING
            decision = fuse(results)
            self.state = State.DONE
            return decision
        except Exception as exc:  # noqa: BLE001 - falha vira NOK, nunca OK
            self.state = State.ERROR
            return Decision(
                ok=False,
                reasons=[f"erro de processamento: {exc}"],
                results=results,
            )
