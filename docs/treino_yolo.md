# Treinar o modelo de hastes (YOLOv8) e usar na estação

Estágio 1: o módulo `yolo_count` **conta hastes** e confere a **peça inteira** em cada
ângulo. A estação roda **só inferência**, via ONNX Runtime — **sem PyTorch/torch** na
máquina. O treino acontece na **nuvem** (Roboflow ou Google Colab) e você baixa só o
modelo pronto (`.onnx`).

```
dataset (labels Roboflow)  →  TREINO (nuvem)  →  modelo .onnx  →  INFERÊNCIA (estação)
data/datasets/peca-valid-*    Roboflow/Colab     models/yolo/      onnxruntime + OpenCV
```

## Classes do modelo

O dataset tem 2 classes, nesta ordem (índice → nome):

- `0: Haste1` — cada haste individual (é o que contamos).
- `1: Peca-inteira` — a peça como um todo (confirma que a peça está no campo de visão).

Isso já está refletido em `config/station.yaml` (`class_names: [Haste1, Peca-inteira]`).
**Use o export YOLOv8 normal** (`data/datasets/peca-valid-v1-yolov8`), não o `-obb`:
contagem não precisa de ângulo.

## Opção A — Treinar e exportar pelo Roboflow (mais simples)

1. Abra o projeto **peca-valid** no Roboflow (workspace `lipemarucis-workspace`).
2. Em **Versions**, use a versão que gerou estas labels (ou gere uma nova com augmentation).
3. Clique em **Train** → escolha **YOLOv8** (detecção). Aguarde o treino na nuvem.
4. Em **Deploy / Download**, exporte os pesos no formato **ONNX**.
5. Salve o arquivo como `models/yolo/peca-valid.onnx` (é o caminho em `station.yaml`).

## Opção B — Treinar no Google Colab (grátis) e exportar ONNX

Em um notebook Colab (que já tem GPU e torch — só na nuvem, não no seu PC):

```python
!pip install ultralytics
from ultralytics import YOLO

# Suba a pasta do dataset (o export YOLOv8 normal) e ajuste o data.yaml:
#   as imagens ficam em train/images, valid/images, test/images.
model = YOLO("yolov8n.pt")                 # nano: leve, bom para começar
model.train(data="data.yaml", epochs=100, imgsz=640)

# Exporta o melhor peso para ONNX:
model.export(format="onnx", opset=12)      # gera runs/detect/train/weights/best.onnx
```

Baixe o `best.onnx` e salve como `models/yolo/peca-valid.onnx`.

## Apontar a estação para o modelo

Já está configurado em `config/station.yaml`:

```yaml
inspections:
  yolo_count:
    model_path: models/yolo/peca-valid.onnx
    class_names: [Haste1, Peca-inteira]
    conf: 0.25
    imgsz: 640
```

Ajuste **`expected_count` por câmera** (cada ângulo enxerga um número de hastes):

```yaml
cameras:
  - id: cam1
    modules:
      - name: yolo_count
        params: { expected_count: 13 }   # nº real de hastes visíveis neste ângulo
```

## Testar

- **Sem GUI:** `python scripts/yolo_smoke.py data/datasets/peca-valid-v1-yolov8/valid/images/<img>.jpg`
  → imprime a contagem e salva a imagem com as caixas em `output/`.
- **Na HMI:** `python -m inspector.hmi.app` → botão **"Testar com imagem..."** ou
  **"Capturar e inspecionar"**; veredito **PEÇA OK** só quando a contagem bate e a
  peça inteira é detectada.

## ⚠️ Sobre o dataset atual

As pastas em `data/datasets/` têm **apenas 7 imagens** (3 de treino). Isso serve para
validar o fluxo (esqueleto), **não** para produção. Para um modelo confiável, colete
**dezenas a centenas de imagens por ângulo**, nas duas câmeras reais, com a iluminação
e o fundo do posto de inspeção — e rotule no Roboflow antes de re-treinar.
