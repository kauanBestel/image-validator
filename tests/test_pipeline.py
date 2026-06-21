from __future__ import annotations

from inspector.acquisition.base import Frame
from inspector.modules.base import InspectionModule, ModuleResult
from inspector.pipeline.state_machine import Part, State, StationStateMachine


class _Always(InspectionModule):
    name = "always"

    def __init__(self, passed: bool):
        self._passed = passed

    def inspect(self, frame: Frame) -> ModuleResult:
        return ModuleResult(
            module=self.name,
            camera_id=frame.camera_id,
            passed=self._passed,
            reason="" if self._passed else "falhou de proposito",
        )


class _Boom(InspectionModule):
    name = "boom"

    def inspect(self, frame: Frame) -> ModuleResult:
        raise RuntimeError("falha simulada de camera/modelo")


def _part() -> Part:
    frame = Frame(image=None, camera_id="cam1", source_id="t.png")
    return Part(part_id="p1", frames={"cam1": frame})


def test_all_pass_is_ok():
    sm = StationStateMachine({"cam1": [_Always(True), _Always(True)]})
    decision = sm.process(_part())
    assert decision.ok
    assert sm.state is State.DONE


def test_any_fail_is_nok():
    sm = StationStateMachine({"cam1": [_Always(True), _Always(False)]})
    decision = sm.process(_part())
    assert not decision.ok
    assert decision.reasons


def test_exception_never_approves_silently():
    sm = StationStateMachine({"cam1": [_Boom()]})
    decision = sm.process(_part())
    assert not decision.ok
    assert sm.state is State.ERROR
