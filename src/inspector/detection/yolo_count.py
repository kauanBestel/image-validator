from __future__ import annotations

"""Detector de objetos YOLOv8 rodando via ONNX Runtime (inferencia, sem torch).

Estagio 1 do validador: conta hastes ('Haste1') e confere a peca inteira
('Peca-inteira'). O modelo e treinado na nuvem (Roboflow/Colab) e exportado
para .onnx; aqui so rodamos a inferencia — nenhum framework de treino (torch)
e necessario, apenas onnxruntime + OpenCV (que ja temos).

Fluxo de detect():
  1. letterbox do frame para imgsz (mantem proporcao, preenche com cinza).
  2. pre-processa (BGR->RGB, /255, HWC->CHW, batch).
  3. session.run -> saida YOLOv8 (1, 4+nc, N).
  4. decodifica (cx,cy,w,h + score por classe), filtra por confianca.
  5. NMS (cv2.dnn.NMSBoxes) e desfaz o letterbox -> caixas no frame original.

O import de onnxruntime e tardio (load()) para manter a dependencia opcional:
quem so usa os modulos classicos nao precisa instalar nada extra.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class Detection:
    """Uma deteccao no frame original."""

    class_id: int
    class_name: str
    conf: float
    box: tuple[int, int, int, int]  # x, y, w, h (canto sup. esquerdo), coords do frame


# ---------- Pre/pos-processamento (funcoes puras, testaveis sem modelo) ----------


def letterbox(image: np.ndarray, imgsz: int, color: int = 114) -> tuple[np.ndarray, float, float, float]:
    """Redimensiona mantendo a proporcao e preenche ate (imgsz, imgsz).

    Retorna (imagem_preenchida, r, dw, dh) onde r e a escala aplicada e (dw, dh)
    o padding em cada lado — usados para desfazer o mapeamento nas caixas.
    """
    h0, w0 = image.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw, dh = (imgsz - new_w) / 2, (imgsz - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color, color, color)
    )
    return padded, r, dw, dh


def decode_output(output: np.ndarray, num_classes: int, conf_thres: float):
    """Decodifica a saida crua do YOLOv8 (1, 4+nc, N) ou (1, N, 4+nc).

    Retorna (boxes_cxcywh, confs, class_ids) em coords do espaco letterboxed,
    ja filtrados por conf_thres. Funcao pura — usada nos testes sem um modelo real.
    """
    arr = np.squeeze(output)  # (4+nc, N) ou (N, 4+nc)
    feat = 4 + num_classes
    if arr.ndim != 2:
        return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64)
    if arr.shape[0] == feat:  # (4+nc, N) -> (N, 4+nc)
        arr = arr.T
    if arr.shape[1] != feat:
        raise ValueError(f"saida YOLO inesperada: shape {output.shape} para nc={num_classes}")

    boxes = arr[:, :4]                 # cx, cy, w, h (coords letterboxed)
    scores = arr[:, 4:]               # (N, nc)
    class_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(scores.shape[0]), class_ids]

    keep = confs >= conf_thres
    return boxes[keep], confs[keep], class_ids[keep]


class YoloCountDetector:
    """Roda um modelo YOLOv8 (.onnx) e devolve as deteccoes de um frame."""

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        class_names: Optional[list[str]] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.class_names = class_names or []
        self._session = None

    # ---------- Carga ----------

    def load(self) -> None:
        """Abre a sessao ONNX. Levanta excecao clara se faltar onnxruntime ou modelo."""
        try:
            import onnxruntime as ort
        except ImportError as exc:  # dependencia opcional nao instalada
            raise RuntimeError(
                "onnxruntime nao instalado — rode 'pip install -e .[yolo]' "
                "(a inferencia YOLO nao precisa de torch, so onnxruntime)"
            ) from exc

        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"modelo YOLO nao encontrado: {self.model_path} — treine no Roboflow e "
                "exporte o .onnx (ver docs/treino_yolo.md)"
            )

        self._session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        # Se o export fixou o tamanho de entrada, respeita-o.
        shape = self._session.get_inputs()[0].shape
        if isinstance(shape[-1], int) and shape[-1] > 0:
            self.imgsz = int(shape[-1])

    def is_ready(self) -> bool:
        return self._session is not None

    # ---------- Inferencia ----------

    def _preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        padded, r, dw, dh = letterbox(bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None]  # (1,3,H,W)
        return np.ascontiguousarray(tensor), r, dw, dh

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        if not self.is_ready():
            raise RuntimeError("detector YOLO sem sessao carregada — chame load()")

        tensor, r, dw, dh = self._preprocess(bgr)
        output = self._session.run(None, {self._input_name: tensor})[0]

        boxes, confs, class_ids = decode_output(output, len(self.class_names), self.conf)
        if len(boxes) == 0:
            return []

        # cx,cy,w,h (letterboxed) -> x,y,w,h (canto sup. esq., letterboxed) para o NMS.
        xywh = boxes.copy()
        xywh[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xywh[:, 1] = boxes[:, 1] - boxes[:, 3] / 2

        idxs = cv2.dnn.NMSBoxes(
            xywh.tolist(), confs.tolist(), self.conf, self.iou
        )
        if len(idxs) == 0:
            return []
        idxs = np.array(idxs).flatten()

        h0, w0 = bgr.shape[:2]
        dets: list[Detection] = []
        for i in idxs:
            # Desfaz o letterbox: remove padding e divide pela escala.
            x = (xywh[i, 0] - dw) / r
            y = (xywh[i, 1] - dh) / r
            w = xywh[i, 2] / r
            h = xywh[i, 3] / r
            x = int(max(0, min(x, w0 - 1)))
            y = int(max(0, min(y, h0 - 1)))
            w = int(min(w, w0 - x))
            h = int(min(h, h0 - y))
            cid = int(class_ids[i])
            name = self.class_names[cid] if cid < len(self.class_names) else str(cid)
            dets.append(Detection(class_id=cid, class_name=name, conf=float(confs[i]), box=(x, y, w, h)))
        return dets

    # ---------- Render ----------

    def annotate(self, bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Desenha as caixas (verde=haste, azul=peca) com rotulo e confianca."""
        img = bgr.copy()
        for d in detections:
            x, y, w, h = d.box
            color = (0, 200, 0) if d.class_name == "Haste1" else (255, 128, 0)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            label = f"{d.class_name} {d.conf:.2f}"
            cv2.putText(
                img, label, (x, max(y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
        return img
