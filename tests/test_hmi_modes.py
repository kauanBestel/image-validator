"""Seletor de modo da HMI (ROI <-> YOLO): rotulos, disponibilidade e precedencia.

So a logica pura — a troca em si mexe em widgets e precisa de display, entao
fica fora dos testes automatizados.
"""

from pathlib import Path

import pytest

from inspector.hmi.app import (
    DEFAULT_MODE_CONFIG,
    MODES,
    _mode_label,
    available_modes,
    resolve_config,
)
from inspector.hmi.state import HMIState


@pytest.fixture
def state(tmp_path) -> HMIState:
    return HMIState(path=tmp_path / "hmi_state.json")


def test_modes_apontam_para_configs_existentes():
    # Se um YAML for renomeado, o seletor some silenciosamente — melhor falhar aqui.
    for label, path in MODES.items():
        assert Path(path).exists(), f"modo '{label}' aponta para {path}, que nao existe"


def test_available_modes_esconde_config_ausente(monkeypatch):
    monkeypatch.setitem(MODES, "FANTASMA", "config/nao_existe.yaml")
    assert "FANTASMA" not in available_modes()


def test_mode_label_conhece_todos_os_modos():
    assert _mode_label("config/station.rod_presence.yaml").startswith("ROI")
    assert _mode_label("config/station.yaml").startswith("YOLO")
    assert "2 cameras" in _mode_label("config/station.yaml")
    assert "1 camera" in _mode_label("config/station.yolo_1cam.yaml")


def test_mode_label_cai_no_nome_do_arquivo_se_avulso():
    assert _mode_label("config/experimento.yaml") == "experimento.yaml"


# ---------- Precedencia: -c > ultimo modo usado > padrao ----------


def test_flag_explicita_vence_o_estado_salvo(state):
    state.set_config_path("config/station.rod_presence.yaml")
    assert resolve_config("config/station.yaml", state) == "config/station.yaml"


def test_sem_flag_usa_o_ultimo_modo_usado(state):
    state.set_config_path("config/station.yaml")
    assert resolve_config(None, state) == "config/station.yaml"


def test_sem_nada_cai_no_modo_roi(state):
    # Padrao e o ROI: funciona sem modelo treinado, o YOLO nao.
    assert resolve_config(None, state) == DEFAULT_MODE_CONFIG


def test_estado_apontando_para_config_apagado_cai_no_padrao(state):
    state.set_config_path("config/foi_apagado.yaml")
    assert resolve_config(None, state) == DEFAULT_MODE_CONFIG


def test_modo_escolhido_sobrevive_a_troca_de_sessao(tmp_path):
    path = tmp_path / "hmi_state.json"
    HMIState(path=path).set_config_path("config/station.yaml")
    assert resolve_config(None, HMIState(path=path)) == "config/station.yaml"
