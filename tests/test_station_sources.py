"""Troca de fonte de camera em runtime (Station.set_camera_source)."""

from __future__ import annotations

import numpy as np
import pytest

from inspector.config import CameraConfig, SourceConfig, StationConfig
from inspector.io.imageio import imwrite
from inspector.station import Station


def _station(tmp_path) -> Station:
    """Estacao minima: 1 camera lendo de uma pasta com uma imagem."""
    sample_dir = tmp_path / "cam1"
    sample_dir.mkdir()
    assert imwrite(sample_dir / "a.png", np.zeros((16, 16, 3), np.uint8))
    cfg = StationConfig(
        station_id="t",
        cameras=[
            CameraConfig(
                id="cam1",
                role="",
                source=SourceConfig(type="file", path=str(sample_dir)),
                modules=[],
            )
        ],
        inspections={},
        output_dir=str(tmp_path / "out"),
    )
    return Station(cfg)


def test_camera_desconhecida_levanta_value_error(tmp_path):
    st = _station(tmp_path)
    st.open()
    with pytest.raises(ValueError):
        st.set_camera_source("cam_fantasma", "file")
    st.close()


def test_webcam_indisponivel_faz_rollback_para_fonte_anterior(tmp_path):
    st = _station(tmp_path)
    st.open()
    # Indice alto o suficiente para nao existir em nenhuma maquina de teste.
    with pytest.raises(RuntimeError):
        st.set_camera_source("cam1", "camera", index=97)
    # A fonte anterior (pasta) foi reaberta e segue capturando.
    assert st.cfg.cameras[0].source.type == "file"
    frames = st.capture_frames()
    assert "cam1" in frames
    st.close()


def test_retrocar_para_file_reabre_a_pasta(tmp_path):
    st = _station(tmp_path)
    st.open()
    st.set_camera_source("cam1", "file")
    frames = st.capture_frames()
    assert "cam1" in frames
    st.close()
