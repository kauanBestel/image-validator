from __future__ import annotations

"""Estado leve da HMI, persistido entre sessoes (JSON).

Guarda escolhas do operador que nao pertencem ao config versionado da estacao:
a ultima categoria (peca) usada por camera e o ultimo modo (config) escolhido,
para reabrir onde parou. Equivalente ao config_manager.default_reference_dir do
MVP Valid_Test, mas sem tocar no station.yaml (que tem comentarios e e versionado).
"""

import json
from pathlib import Path

DEFAULT_PATH = Path("config") / "hmi_state.json"


class HMIState:
    """Leitura/escrita tolerante a falhas de um pequeno JSON de preferencias."""

    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = Path(path)
        self.data: dict = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 — estado corrompido nao deve derrubar a HMI
                self.data = {}

    def get_reference_dir(self, camera_id: str) -> str | None:
        return self.data.get("reference_dir", {}).get(camera_id)

    def set_reference_dir(self, camera_id: str, path: str) -> None:
        self.data.setdefault("reference_dir", {})[camera_id] = str(path)
        self._save()

    def get_camera_source(self, camera_id: str) -> dict | None:
        """Fonte escolhida pelo operador para uma camera: {'type', 'index'}."""
        return self.data.get("camera_source", {}).get(camera_id)

    def set_camera_source(self, camera_id: str, src_type: str, index: int) -> None:
        self.data.setdefault("camera_source", {})[camera_id] = {
            "type": src_type,
            "index": int(index),
        }
        self._save()

    def get_config_path(self) -> str | None:
        """Ultimo modo (caminho do station YAML) escolhido pelo operador."""
        return self.data.get("config_path")

    def set_config_path(self, path: str) -> None:
        self.data["config_path"] = str(path)
        self._save()

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001 — persistencia e best-effort
            pass
