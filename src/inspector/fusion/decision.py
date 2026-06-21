from __future__ import annotations

from dataclasses import dataclass, field

from ..modules.base import ModuleResult


@dataclass
class Decision:
    """Veredito final da peca, com os motivos de reprovacao (se houver)."""

    ok: bool
    reasons: list[str] = field(default_factory=list)
    results: list[ModuleResult] = field(default_factory=list)


def fuse(results: list[ModuleResult]) -> Decision:
    """OK <=> todos os modulos passaram em todas as cameras.

    Viés conservador: qualquer reprovacao em qualquer modulo/camera => NOK.
    O custo de um defeito que escapa supera o de um falso-reprovado.
    """
    failed = [r for r in results if not r.passed]
    ok = len(failed) == 0
    reasons = [f"[{r.camera_id}/{r.module}] {r.reason}" for r in failed]
    return Decision(ok=ok, reasons=reasons, results=results)
