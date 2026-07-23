"""Leitura/escrita de imagens com caminhos nao-ASCII (limitacao do cv2 no Windows)."""

from __future__ import annotations

import numpy as np

from inspector.io.imageio import imread, imwrite


def test_roundtrip_com_acento_no_caminho(tmp_path):
    p = tmp_path / "Peça-A" / "gôlden.png"
    p.parent.mkdir()
    img = np.full((8, 8, 3), 200, np.uint8)
    assert imwrite(p, img)
    back = imread(p)
    assert back is not None
    assert back.shape == (8, 8, 3)
    assert (back == img).all()


def test_imread_devolve_none_para_arquivo_ausente(tmp_path):
    assert imread(tmp_path / "não_existe.png") is None


def test_imread_devolve_none_para_arquivo_vazio(tmp_path):
    p = tmp_path / "vazio.png"
    p.write_bytes(b"")
    assert imread(p) is None
