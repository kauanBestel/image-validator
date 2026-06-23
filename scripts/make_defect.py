"""Gera uma imagem de defeito sintetico a partir da golden (peca OK).

Apaga uma ROI (substitui pela cor mediana das bordas) simulando uma haste
ausente. Util para validar a deteccao quando nao ha foto real de defeito.

Uso (a partir da raiz do projeto):
    python scripts/make_defect.py <reference_dir> [id_da_roi] [-o saida.png]

Sem id, lista as ROIs e apaga a primeira. Saida padrao: <reference_dir>/defeito_sintetico_<id>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inspector.detection.roi_presence import ROI, load_rois  # noqa: E402


def erase_roi(img: np.ndarray, roi: ROI) -> np.ndarray:
    x, y, w, h = roi.x, roi.y, roi.w, roi.h
    band = 4
    samples = []
    if y - band >= 0:
        samples.append(img[y - band : y, x : x + w].reshape(-1, 3))
    if y + h + band <= img.shape[0]:
        samples.append(img[y + h : y + h + band, x : x + w].reshape(-1, 3))
    if x - band >= 0:
        samples.append(img[y : y + h, x - band : x].reshape(-1, 3))
    if x + w + band <= img.shape[1]:
        samples.append(img[y : y + h, x + w : x + w + band].reshape(-1, 3))
    med = (
        np.median(np.vstack(samples), axis=0).astype(np.uint8)
        if samples
        else np.zeros(3, np.uint8)
    )
    out = img.copy()
    out[y : y + h, x : x + w] = med
    noise = np.random.randint(-8, 8, out[y : y + h, x : x + w].shape, dtype=np.int16)
    out[y : y + h, x : x + w] = np.clip(
        out[y : y + h, x : x + w].astype(np.int16) + noise, 0, 255
    ).astype(np.uint8)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference_dir", help="diretorio com golden + rois.json")
    ap.add_argument("roi_id", nargs="?", help="id da ROI a apagar (default: a primeira)")
    ap.add_argument("-o", "--out", help="caminho de saida")
    args = ap.parse_args()

    ref_dir = Path(args.reference_dir)
    ref_name, rois = load_rois(ref_dir)
    if not rois:
        sys.exit("nenhuma ROI definida.")

    print("ROIs disponiveis:")
    for r in rois:
        print(f"  - {r.id}  ({r.w}x{r.h} em {r.x},{r.y})")

    roi = next((r for r in rois if r.id == args.roi_id), None) if args.roi_id else rois[0]
    if roi is None:
        sys.exit(f"ROI '{args.roi_id}' nao encontrada.")
    if not args.roi_id:
        print(f"\nNenhum id fornecido. Usando: {roi.id}")

    img = cv2.imread(str(ref_dir / ref_name))
    if img is None:
        sys.exit(f"falha ao ler {ref_dir / ref_name}")

    out_path = Path(args.out) if args.out else ref_dir / f"defeito_sintetico_{roi.id}.png"
    cv2.imwrite(str(out_path), erase_roi(img, roi))
    print(f"\nDefeito sintetico ('{roi.id}' apagada) salvo em:\n  {out_path}")
    print("Carregue em 'Testar com imagem...' na HMI para validar a deteccao.")


if __name__ == "__main__":
    main()
