# image-validator

Estacao de inspecao visual de hastes e soldas — decide **OK / NOK** para pecas
com hastes projetadas. Abordagem **hibrida**: visao classica (OpenCV) onde o
problema e deterministico (presenca, geometria) e machine learning onde e
variavel e sutil (anomalias, qualidade de solda).

A arquitetura de producao completa esta em [arquitetura_definitiva.md](arquitetura_definitiva.md).
A **documentacao detalhada do sistema atual** (como funciona, com diagramas) esta
em [docs/DOCUMENTACAO.md](docs/DOCUMENTACAO.md).
Este repositorio comeca pelo **walking skeleton**: uma fatia vertical fina que
atravessa todas as camadas e roda ponta a ponta.

## Estado atual (Fase 1 — presenca de hastes)

```
captura (trigger) -> alinhamento -> ROIs -> fusao -> decisao -> log + HMI
```

- **Aquisicao** desacoplada do hardware: `FrameSource` com `FileFrameSource`
  (pasta de imagens) e `CameraFrameSource` (webcam). Cada `capture()` = um
  disparo. Troca-se por GenICam quando a camera industrial chegar, sem mexer no
  pipeline.
- **Modulo principal**: `rod_presence` — compara cada frame a uma imagem
  **golden** (peca OK). Alinha por homografia **ORB+RANSAC** (tolera variacao de
  pose, dispensa nest perfeito) e mede densidade de bordas em cada **ROI**
  (uma por haste). Razao baixa = haste ausente. Deterministico, sem treino.
  - Alternativa por contagem de blobs (backlight): modulo `rod_count`.
- **Fusao/decisao**: NOK se qualquer modulo/camera reprovar (vies conservador).
- **Log**: JSONL com toda peca + imagem anotada (NOK sempre; OK por amostragem).
- **HMI (customtkinter)**: o operador **aciona a captura**, ve OK/NOK + motivo e
  imagem anotada; edita as ROIs num editor visual; testa com imagens do disco.

> O algoritmo (golden + alinhamento + presenca por ROI) foi validado sobre a
> peca real antes de virar codigo: discrimina presenca/ausencia com folga e o
> alinhamento aguenta o brilho metalico.

## Estrutura

```
src/inspector/
  acquisition/   FrameSource: file_source, camera_source (capture() sob demanda)
  detection/     roi_presence: golden + alinhamento ORB + presenca por ROI
  modules/       rod_presence (Fase 1), rod_count (alternativa); proximos: metrologia, anomalia, solda
  pipeline/      maquina de estados (Ocioso->Capturando->Analisando->Decidindo)
  fusion/        decisao OK/NOK + motivos
  io/            log de resultados + imagens
  hmi/           app (HMI customtkinter), roi_editor, display (anotacao)
  station.py     orquestrador: captura + inspeciona uma peca por vez
  config.py      carrega config/station.yaml
  main.py        CLI batch (wiring + execucao)
config/station.yaml      cameras, modulos, reference_dir (externalizado)
data/reference/cam1/     golden (peca OK) + rois.json  <- versionado (baseline)
data/samples/cam1/       imagens de entrada para a CLI (coloque as reais aqui)
scripts/make_defect.py   gera defeito sintetico (apaga uma ROI) para testar
tests/                   testes do detector, modulos e pipeline
```

## Como rodar

```powershell
# 1) ambiente
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]

# 2) HMI (modelo da estacao: operador aciona a captura)
inspector-gui

# 3) CLI batch sobre data/samples/cam1 (automacao/testes)
inspector

# 4) testes
pytest
```

Resultados (log + imagens anotadas) saem em `output/`.

### Fluxo na HMI

0. **Modo** (topo da sidebar) — alterna a estacao inteira entre **ROI ·
   presenca** (sem modelo), **YOLO · 2 cameras** e **YOLO · 1 camera**. Cada
   modo e um station YAML em `config/`; o ultimo escolhido e lembrado entre
   sessoes.
1. **🎯 Configurar ROIs** — abre o editor visual sobre a golden; arraste o mouse
   sobre cada haste, ajuste o threshold, salve (`rois.json`).
2. **▶ Capturar e inspecionar** — dispara a captura de uma peca e mostra OK/NOK.
3. **🖼 Testar com imagem...** — roda o detector sobre uma foto do disco.
4. **📷 Preview** — visualiza a camera ao vivo para enquadrar a peca.
5. **📸 Salvar frame do preview** — grava o frame atual do preview na pasta da
   peca ativa (vira a golden: em seguida a HMI oferece abrir o editor de ROIs).
   Nos modos YOLO, pergunta onde salvar — bom para coletar imagens de treino.

### Sem foto de defeito? Gere uma sintetica

```powershell
python scripts/make_defect.py data/reference/cam1 haste_3
```

Apaga a ROI `haste_3` da golden e salva uma imagem de defeito — carregue em
**🖼 Testar com imagem...** para ver a deteccao pegar a haste ausente.

## Usando suas imagens / sua peca

1. Coloque uma **foto da peca OK** em `data/reference/cam1/` (a golden).
2. Em [config/station.yaml](config/station.yaml), confira `reference_dir` da camera.
3. Abra `inspector-gui` → **Configurar ROIs** → marque uma ROI por haste → salve.
4. Capture/teste pecas. Calibre o threshold por ROI no editor contra pecas reais.

Para usar a webcam em vez de pasta, selecione-a no dropdown da secao
**Cameras** da HMI (**🔄 Atualizar cameras** procura as conectadas; a escolha
vale so para a sessao da HMI e e lembrada entre aberturas, sem tocar no YAML).
Para fixar em definitivo, troque a `source` da camera no YAML para
`type: camera` e `index: 0`.

## Proximos passos (ver roadmap na arquitetura)

- **Fase 2** — metrologia de hastes (angulo/comprimento/retidao) como novo modulo.
- **Camera 2** — descomentar no YAML; a fusao ja combina as duas vistas.
- **Fase 3+** — anomalia (ML, anomalib) e, depois, qualidade de solda.
- **Hardware** — implementar `GenICamFrameSource` (Basler pylon / FLIR Spinnaker).
