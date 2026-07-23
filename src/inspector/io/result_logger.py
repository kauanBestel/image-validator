from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from ..fusion.decision import Decision
from .imageio import imwrite


class ResultLogger:
    """Registra cada inspecao e arquiva imagens anotadas.

    Politica (arquitetura secao 10): toda peca NOK retida; OK so por amostragem.
    Rastreabilidade: 100% das pecas logadas no JSONL.
    """

    def __init__(self, output_dir: str | Path, save_ok: bool = False):
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "results.jsonl"
        self.save_ok = save_ok

    def log(
        self,
        part_id: str,
        decision: Decision,
        annotated: dict[str, np.ndarray],
    ) -> dict:
        result = "OK" if decision.ok else "NOK"
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "part_id": part_id,
            "result": result,
            "reasons": decision.reasons,
            "modules": [
                {
                    "camera": r.camera_id,
                    "module": r.module,
                    "passed": r.passed,
                    "value": r.value,
                    "expected": r.expected,
                }
                for r in decision.results
            ],
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if (not decision.ok) or self.save_ok:
            for cam_id, img in annotated.items():
                fname = f"{part_id}_{cam_id}_{result}.png"
                imwrite(self.images_dir / fname, img)

        return record
