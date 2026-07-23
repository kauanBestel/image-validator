# Documentação do Sistema — image-validator

> Documentação **as-built**: descreve o sistema **como ele está implementado hoje**
> (Fase 1 — presença de hastes). Para a visão de produção de longo prazo (ML de
> solda, fleet, MLOps), veja [arquitetura_definitiva.md](../arquitetura_definitiva.md).

---

## Índice

1. [Visão geral](#1-visão-geral)
2. [Filosofia](#2-filosofia)
3. [Mapa de diretórios](#3-mapa-de-diretórios)
4. [Arquitetura em camadas](#4-arquitetura-em-camadas)
5. [Conceitos centrais (tipos de dados)](#5-conceitos-centrais-tipos-de-dados)
6. [Fluxo de dados ponta a ponta](#6-fluxo-de-dados-ponta-a-ponta)
7. [O algoritmo `rod_presence` em detalhe](#7-o-algoritmo-rod_presence-em-detalhe)
8. [Máquina de estados](#8-máquina-de-estados)
9. [Fusão e decisão](#9-fusão-e-decisão)
10. [Aquisição (abstração de câmera)](#10-aquisição-abstração-de-câmera)
11. [HMI (customtkinter) e modelo de threads](#11-hmi-customtkinter-e-modelo-de-threads)
12. [Editor de ROIs e calibração](#12-editor-de-rois-e-calibração)
13. [Configuração](#13-configuração)
14. [Log e rastreabilidade](#14-log-e-rastreabilidade)
15. [Como rodar (CLI e GUI)](#15-como-rodar-cli-e-gui)
16. [Testes](#16-testes)
17. [Como estender](#17-como-estender)
18. [Limitações e próximos passos](#18-limitações-e-próximos-passos)
19. [Diagrama de classes geral](#19-diagrama-de-classes-geral)

---

## 1. Visão geral

O **image-validator** é uma estação de inspeção visual que decide **OK / NOK** para
peças com hastes projetadas. O operador **aciona a captura** de uma peça; o sistema
fotografa, inspeciona e mostra o veredito com o motivo.

A inspeção atual (**Fase 1**) é **presença de hastes**: dada uma imagem de
referência *golden* (peça boa) com as posições das hastes marcadas (ROIs), o
sistema compara cada peça nova contra essa referência e sinaliza qualquer haste
ausente.

```mermaid
flowchart LR
    OP[Operador aciona captura] --> CAP[Captura - arquivo ou camera]
    CAP --> ALN[Alinha a golden - ORB+RANSAC]
    ALN --> ROI[Checa cada ROI - bordas]
    ROI --> FUS[Fusao / decisao OK-NOK]
    FUS --> HMI[HMI: veredito + motivo + imagem]
    FUS --> LOG[(Log JSONL + imagens)]
```

O ponto-chave de robustez: o sistema **alinha** cada captura à golden antes de
medir. Isso compensa variação de pose/ângulo/perspectiva e **dispensa um gabarito
mecânico perfeito** — algo validado na peça real antes de virar código.

---

## 2. Filosofia

| Natureza do problema | Abordagem | Neste projeto |
|---|---|---|
| Determinístico, regra clara | **Visão clássica (OpenCV)** | Presença de hastes (Fase 1), futura metrologia |
| Variável, sutil | **Machine learning** | Anomalia de hastes, qualidade de solda (fases futuras) |

Hoje só existe a parte **clássica**. A arquitetura é **modular**: cada inspeção é
um *módulo* independente que implementa um contrato único, e cada câmera é
processada de forma independente, com **fusão só na decisão**. Trocar o algoritmo
(ou adicionar ML depois) é adicionar um módulo — o resto do pipeline não muda.

---

## 3. Mapa de diretórios

```
src/inspector/
  acquisition/
    base.py          Frame + FrameSource (interface: open/close/frames/capture)
    file_source.py   FileFrameSource  (pasta de imagens; capture() cicla)
    camera_source.py CameraFrameSource (webcam via OpenCV)
  detection/
    roi_presence.py  ROIPresenceDetector + ROI + DetectionResult + persistência
  modules/
    base.py          InspectionModule (contrato) + ModuleResult + Annotation
    rod_presence.py  módulo Fase 1 (embrulha o detector)
    rod_count.py     alternativa por contagem de blobs (backlight)
  fusion/
    decision.py      Decision + fuse() (NOK se qualquer módulo reprovar)
  pipeline/
    state_machine.py StationStateMachine + Part + State
  io/
    result_logger.py ResultLogger (JSONL + imagens anotadas)
  hmi/
    app.py           HMI customtkinter (trigger, threads, preview, teste)
    roi_editor.py    editor visual de ROIs
    display.py       annotate() (desenha caixas + veredito sobre a imagem)
  station.py         Station: orquestra captura + inspeção de 1 peça
  config.py          carrega config/station.yaml em dataclasses
  main.py            CLI batch + factories build_source/build_module

config/station.yaml      câmeras, módulos, reference_dir
data/reference/cam1/     golden (peça OK) + rois.json  ← versionado (baseline)
data/samples/cam1/       imagens de entrada para a CLI
scripts/make_defect.py   gera defeito sintético (apaga uma ROI)
tests/                   testes do detector, módulos e pipeline
```

---

## 4. Arquitetura em camadas

Cada camada depende só da **interface** da camada abaixo, nunca da implementação
concreta. É isso que permite trocar "pasta de imagens" por "câmera GenICam" ou
"contagem de blobs" por "ML" sem reescrever o resto.

```mermaid
flowchart TD
    subgraph UI[Interface]
        GUI[hmi/app.py - HMI customtkinter]
        CLI[main.py - CLI batch]
    end
    subgraph ORQ[Orquestracao]
        ST[station.py - Station]
        SM[pipeline - StationStateMachine]
    end
    subgraph DOM[Dominio da inspecao]
        MOD[modules - InspectionModule]
        DET[detection - ROIPresenceDetector]
        FUS[fusion - fuse / Decision]
    end
    subgraph INFRA[Infra]
        ACQ[acquisition - FrameSource]
        LOG[io - ResultLogger]
        CFG[config - station.yaml]
    end

    GUI --> ST
    CLI --> SM
    ST --> SM
    ST --> ACQ
    ST --> LOG
    SM --> MOD
    MOD --> DET
    SM --> FUS
    CFG --> ST
    CFG --> CLI
```

> A CLI (`main.py`) monta o pipeline diretamente; a GUI usa o orquestrador
> `Station`, que encapsula o mesmo pipeline para o modelo "uma peça por vez".

---

## 5. Conceitos centrais (tipos de dados)

Cinco estruturas atravessam todo o sistema:

| Tipo | Onde | Papel |
|---|---|---|
| `Frame` | acquisition/base.py | Uma imagem capturada + metadados (`camera_id`, `source_id`, `timestamp`) |
| `Part` | pipeline/state_machine.py | Uma **peça** = um `Frame` por câmera (capturas simultâneas) |
| `ModuleResult` | modules/base.py | Veredito de **um módulo** para **um frame** (passou? valor? motivo? caixas? `overlay`) |
| `Decision` | fusion/decision.py | Veredito **final** da peça (OK/NOK + motivos + todos os ModuleResult) |
| `DetectionResult` | detection/roi_presence.py | Saída crua do detector (alinhou? ROIs presentes/ausentes) |

```mermaid
classDiagram
    class Frame {
        +ndarray image
        +str camera_id
        +str source_id
        +datetime timestamp
    }
    class Part {
        +str part_id
        +dict frames
    }
    class ModuleResult {
        +str module
        +str camera_id
        +bool passed
        +Any value
        +Any expected
        +str reason
        +list~Annotation~ annotations
        +ndarray overlay
    }
    class Decision {
        +bool ok
        +list~str~ reasons
        +list~ModuleResult~ results
    }
    Part "1" o-- "N" Frame
    Decision "1" o-- "N" ModuleResult
```

Detalhe importante: `ModuleResult.overlay` é uma **imagem base opcional** para
desenhar as anotações. O `rod_presence` devolve nela o **frame já alinhado** —
porque as caixas das ROIs estão nas coordenadas da referência, não do frame
original. O `annotate()` usa esse overlay como base quando presente.

---

## 6. Fluxo de dados ponta a ponta

A peça percorre: **captura → análise (módulos) → decisão (fusão) → ação (HMI/log)**.

```mermaid
flowchart LR
    A[FrameSource.capture] -->|Frame por camera| B[Part]
    B --> C[StationStateMachine.process]
    C -->|para cada camera/modulo| D[InspectionModule.inspect]
    D -->|ModuleResult| E[fuse]
    E -->|Decision| F[annotate]
    F -->|imagem anotada| G[HMI / ResultLogger]
    E --> G
```

### Sequência completa (trigger na HMI)

```mermaid
sequenceDiagram
    participant OP as Operador
    participant HMI as HMI (app.py)
    participant W as Thread worker
    participant ST as Station
    participant SM as StateMachine
    participant MOD as rod_presence
    participant DET as Detector
    participant LOG as ResultLogger

    OP->>HMI: clica "Capturar e inspecionar"
    HMI->>W: dispara thread (UI nao trava)
    W->>ST: capture_and_inspect()
    ST->>ST: capture_frames() (1 Frame/camera)
    ST->>SM: process(Part)
    SM->>MOD: inspect(frame)
    MOD->>DET: detect(image)
    DET-->>MOD: DetectionResult (alinhou? ausentes?)
    MOD-->>SM: ModuleResult (+overlay alinhado)
    SM->>SM: fuse() -> Decision
    SM-->>ST: Decision
    ST->>ST: annotate() (cada camera)
    ST->>LOG: log(part_id, decision, imagens)
    ST-->>W: InspectionOutcome
    W-->>HMI: publica na fila (queue)
    HMI->>HMI: poll via after() -> mostra veredito + imagem
    HMI-->>OP: OK / NOK + motivo
```

---

## 7. O algoritmo `rod_presence` em detalhe

É o coração do sistema. Lógica em [detection/roi_presence.py](../src/inspector/detection/roi_presence.py),
embrulhada como módulo em [modules/rod_presence.py](../src/inspector/modules/rod_presence.py).

### 7.1 Ideia

Comparar cada peça contra uma **golden** (peça OK). Em vez de comparar a imagem
inteira (frágil), comparamos **só dentro de cada ROI** (uma por haste) — e antes
disso **alinhamos** a peça à golden, para que as ROIs caiam no lugar certo mesmo
com pose diferente.

A métrica de presença é **densidade de bordas (Canny)**: uma haste presente gera
muitas bordas na sua ROI; ausente, a região fica "lisa" e a contagem de bordas
despenca. Compara-se a razão `bordas_no_frame / bordas_na_golden` contra um
*threshold* por ROI.

### 7.2 Pré-cálculo (uma vez, ao carregar a golden)

```mermaid
flowchart TD
    G[Golden + rois.json] --> K[ORB: keypoints+descritores da golden]
    G --> E[Para cada ROI: Canny -> contagem de bordas de referencia]
    K --> S[(estado do detector)]
    E --> S
```

### 7.3 Por frame (`detect`)

```mermaid
flowchart TD
    F[Frame da peca] --> ORB[ORB no frame: keypoints+descritores]
    ORB --> M[BFMatcher Hamming + crossCheck]
    M --> H{findHomography RANSAC<br/>inliers suficientes?}
    H -- nao --> FAIL[aligned_ok=False -> NOK<br/>'alinhamento falhou']
    H -- sim --> W[warpPerspective: frame -> espaco da golden]
    W --> LOOP[Para cada ROI no frame alinhado]
    LOOP --> C[Canny na ROI -> contagem de bordas]
    C --> R[razao = bordas_frame / bordas_ref]
    R --> P{razao >= threshold da ROI?}
    P -- sim --> PRES[presente - caixa verde]
    P -- nao --> AUS[ausente - caixa vermelha]
    PRES --> AGG[DetectionResult]
    AUS --> AGG
```

### 7.4 Parâmetros (constantes validadas, em `roi_presence.py`)

| Parâmetro | Valor | Significado |
|---|---|---|
| `_ORB_FEATURES` | 2000 | nº de features ORB por imagem |
| `_MIN_DESCRIPTORS` | 20 | mínimo de descritores p/ tentar alinhar |
| `_MIN_MATCHES` | 20 | mínimo de correspondências p/ homografia |
| `_MIN_INLIERS` | 15 | mínimo de inliers RANSAC p/ confiar no alinhamento |
| `_RANSAC_REPROJ` | 5.0 | tolerância de reprojeção do RANSAC (px) |
| `_CANNY_LO/_HI` | 50 / 150 | limiares do Canny |
| `threshold` (por ROI) | 0.5 (default) | razão mínima de bordas p/ "presente"; **calibrável no editor** |

### 7.5 Tradução para `ModuleResult` (o módulo)

- **Alinhamento falhou** → `passed=False`, `reason="alinhamento falhou..."`,
  `overlay=` frame original (degradação graciosa: nunca aprova às cegas).
- **Alinhou** → `passed = (nenhuma ausente)`, `value="P/T"` (presentes/total),
  `reason="hastes ausentes: ..."` se houver, `annotations=` uma caixa por ROI
  (verde/vermelha), `overlay=` frame alinhado.

### 7.6 Por que isso é robusto (e onde quebra)

- ✅ **Pose/ângulo**: o alinhamento absorve. Validado com warp sintético da peça real.
- ✅ **Explicável**: cada decisão tem ROI, score e threshold visíveis.
- ⚠️ **Iluminação**: bordas dependem de contraste; luz inconsistente muda a razão.
- ⚠️ **Superfície espelhada/lisa**: pode faltar feature p/ ORB → falha de alinhamento.
- ⚠️ Detecta **presença/ausência**, não geometria (entortado/comprimento) nem solda.

---

## 8. Máquina de estados

[pipeline/state_machine.py](../src/inspector/pipeline/state_machine.py) implementa
a estação como máquina de estados. Qualquer exceção em um módulo vira **NOK**
(degradação graciosa — nunca aprova silenciosamente).

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> CAPTURING: process(part)
    CAPTURING --> ANALYZING: frames prontos
    ANALYZING --> DECIDING: resultados dos modulos
    DECIDING --> DONE: Decision (OK/NOK)
    ANALYZING --> ERROR: excecao (camera/modelo)
    ERROR --> DONE: vira NOK
    DONE --> [*]
```

---

## 9. Fusão e decisão

[fusion/decision.py](../src/inspector/fusion/decision.py) combina todos os
`ModuleResult` (de todas as câmeras e módulos) em uma `Decision`:

- `OK` ⟺ **todos** os módulos passaram em **todas** as câmeras.
- Qualquer reprovação ⇒ `NOK` (**viés conservador**: o custo de um defeito que
  escapa supera o de um falso-reprovado).
- Cada motivo é formatado como `[camera/modulo] motivo`, para diagnóstico.

```mermaid
flowchart LR
    R1[ModuleResult cam1] --> FU[fuse]
    R2[ModuleResult cam2] --> FU
    FU --> D{algum reprovou?}
    D -- sim --> NOK[Decision ok=False + motivos]
    D -- nao --> OK[Decision ok=True]
```

---

## 10. Aquisição (abstração de câmera)

Todo o pipeline conhece **apenas** a interface `FrameSource`. Hoje há duas
implementações; amanhã uma `GenICamFrameSource` entra com o mesmo contrato.

```mermaid
classDiagram
    class FrameSource {
        <<abstract>>
        +str camera_id
        +open()
        +close()
        +frames() Iterator~Frame~
        +capture() Frame
    }
    class FileFrameSource {
        +Path path
        +capture() Frame
    }
    class CameraFrameSource {
        +int index
        +capture() Frame
        +list_available() list$
    }
    class GenICamFrameSource {
        <<futuro>>
    }
    FrameSource <|-- FileFrameSource
    FrameSource <|-- CameraFrameSource
    FrameSource <|.. GenICamFrameSource
```

Dois modos de consumo:

- **`frames()`** — iterador (modelo *batch* da CLI: varre a fonte inteira).
- **`capture()`** — **um disparo sob demanda** (modelo *event-driven* da HMI: é o
  que o botão "Capturar" aciona). No `FileFrameSource` devolve a próxima imagem
  ciclando; na câmera, lê um frame; no hardware real, dispararia o trigger.

---

## 11. HMI (customtkinter) e modelo de threads

[hmi/app.py](../src/inspector/hmi/app.py). Regra de ouro do tkinter/customtkinter:
**só a thread principal toca widgets**. Por isso a inspeção (potencialmente lenta,
sobretudo quando entrar ML) roda numa **thread worker** que publica o resultado
numa `queue.Queue`; a UI **drena a fila na thread principal** via `after()`.

```mermaid
flowchart LR
    subgraph MAIN[Thread principal - UI]
        BTN[botao Capturar] --> SPAWN[cria worker]
        POLL[after loop - poll da fila] --> RENDER[mostra veredito + imagem]
    end
    subgraph WORKER[Thread worker]
        CAP[Station.capture_and_inspect] --> PUT[queue.put outcome]
    end
    SPAWN --> CAP
    PUT -.-> POLL
```

Recursos da HMI:

| Botão | Ação |
|---|---|
| ▶ Capturar e inspecionar | trigger: captura 1 peça → inspeciona → mostra OK/NOK + motivo |
| 🖼 Testar com imagem... | roda o detector sobre uma foto do disco (sem câmera) |
| 🎯 Configurar ROIs | abre o editor de ROIs; ao fechar, recarrega (`reload_modules`) |
| 📷 Preview | stream da câmera (thread) para enquadrar a peça |

O `Station.inspect_image()` reusa o **mesmo** pipeline da captura — "testar com
imagem" não é um caminho paralelo, é a mesma inspeção com a fonte trocada.

---

## 12. Editor de ROIs e calibração

[hmi/roi_editor.py](../src/inspector/hmi/roi_editor.py). O operador marca **uma vez**
onde cada haste deve aparecer, sobre a golden. Painel lateral em customtkinter;
área de desenho em `tkinter.Canvas` (customtkinter não tem canvas).

```mermaid
flowchart TD
    OPEN[Abre editor sobre reference_dir] --> IMG[Carrega golden]
    IMG --> DRAW[Arrasta o mouse -> cria ROI]
    DRAW --> TUNE[Ajusta ID e threshold por ROI]
    TUNE --> SAVE[Salva rois.json]
    SAVE --> RELOAD[HMI: reload_modules -> detector re-le ROIs]
```

**Calibração do threshold**: menor = mais tolerante (aceita menos bordas como
"presente"); maior = mais exigente. Calibre contra peças reais boas e com defeito.
A HMI mostra `score/threshold` em cada ROI para guiar o ajuste.

Sem foto de defeito? [scripts/make_defect.py](../scripts/make_defect.py) apaga uma
ROI da golden e gera uma imagem de defeito sintético para testar a detecção.

---

## 13. Configuração

### 13.1 `config/station.yaml`

Toda a configuração que muda entre estações/lotes mora aqui, **não no código**.

```yaml
station:
  id: station-01
cameras:
  - id: cam1
    role: top
    source:
      type: file            # file | camera
      path: data/samples/cam1   # type=file
      # type: camera; index: 0  # type=camera (webcam)
    modules:
      - rod_presence
inspections:
  rod_presence:
    reference_dir: data/reference/cam1   # golden + rois.json
output:
  dir: output
  save_ok: false            # NOK sempre salvo; OK só se true
```

| Campo | Significado |
|---|---|
| `cameras[].source.type` | `file` (pasta) ou `camera` (webcam) |
| `cameras[].source.path` | pasta de imagens (type=file) |
| `cameras[].source.index` | índice da webcam (type=camera) |
| `cameras[].modules` | lista de módulos rodados nessa câmera |
| `inspections.rod_presence.reference_dir` | onde está a golden + `rois.json` |
| `output.save_ok` | salvar também imagens OK (amostragem) |

### 13.2 `rois.json` (em `reference_dir`)

Produzido pelo editor de ROIs. É a "verdade" da inspeção (posições + thresholds).

```json
{
  "reference_image": "haste.png",
  "rois": [
    { "id": "haste_1", "x": 190, "y": 92, "w": 48, "h": 30, "threshold": 0.5 }
  ]
}
```

| Campo | Significado |
|---|---|
| `reference_image` | nome do arquivo golden no diretório |
| `rois[].id` | identificador da haste (aparece no motivo do NOK) |
| `rois[].x,y,w,h` | retângulo da ROI em px (coords da golden) |
| `rois[].threshold` | razão mínima de bordas para "presente" |

---

## 14. Log e rastreabilidade

[io/result_logger.py](../src/inspector/io/result_logger.py):

- **`output/results.jsonl`** — uma linha por peça (timestamp, part_id, resultado,
  motivos, resultados por módulo). Rastreabilidade de 100% das peças.
- **`output/images/`** — imagem anotada. **NOK sempre** salvo; OK só se
  `save_ok: true` (política da arquitetura: retém defeitos, amostra os bons).

Exemplo de linha:

```json
{"timestamp":"2026-06-22T18:30:00","part_id":"part_0001","result":"NOK",
 "reasons":["[cam1/rod_presence] hastes ausentes: haste_3"],
 "modules":[{"camera":"cam1","module":"rod_presence","passed":false,"value":"4/5","expected":"5/5"}]}
```

---

## 15. Como rodar (CLI e GUI)

```powershell
# ambiente
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]

# HMI (modelo da estação: operador aciona a captura)
inspector-gui

# CLI batch sobre data/samples/cam1 (automação/testes)
inspector
inspector --show     # abre janela por peça

# testes
pytest
```

| Forma | Quando usar |
|---|---|
| `inspector-gui` | operação real — trigger, veredito visual, editor de ROIs |
| `inspector` (CLI) | automação, regressão, processar uma pasta inteira |

---

## 16. Testes

[tests/](../tests/) — rodam *headless* (sem display):

| Arquivo | Cobre |
|---|---|
| `test_rod_presence.py` | detector: presença, ausência, alinhamento sob pose; módulo: ModuleResult/overlay; smoke com a referência real |
| `test_rod_count.py` | módulo alternativo por contagem de blobs |
| `test_pipeline.py` | máquina de estados: OK, NOK, exceção → nunca aprova |

```mermaid
flowchart LR
    UNIT[Detector sintetico<br/>textura + ROIs] --> A[presenca]
    UNIT --> B[ausencia]
    UNIT --> C[alinhamento warp]
    REAL[Referencia real<br/>data/reference/cam1] --> D[smoke golden = OK]
```

---

## 17. Como estender

### Adicionar um módulo de inspeção

```mermaid
flowchart LR
    NEW[Nova classe X<br/>InspectionModule] --> IMPL[implementa inspect frame -> ModuleResult]
    IMPL --> REG[main.build_module: registra 'x']
    REG --> CFG[station.yaml: inspections.x + modules: - x]
```

1. Crie `modules/x.py` com `class X(InspectionModule)` e `inspect()`.
2. Registre em `build_module()` ([main.py](../src/inspector/main.py)).
3. Adicione a config em `inspections.x` e liste `- x` na câmera.
   A fusão e o log já incorporam o novo módulo automaticamente.

### Adicionar a 2ª câmera

Descomente o bloco `cam2` no `station.yaml`. A `fuse()` já combina as duas vistas
(NOK se qualquer uma reprovar).

### Trocar para câmera industrial (GenICam)

Implemente `GenICamFrameSource(FrameSource)` com `open/close/capture` (SDK Basler
pylon / FLIR Spinnaker) e registre em `build_source()`. HMI e módulos não mudam.

---

## 18. Limitações e próximos passos

**Limitações atuais (conscientes):**

- Detecta **presença/ausência**, não geometria nem solda.
- Sensível à **iluminação**; thresholds precisam de calibração por ROI.
- Alinhamento pode falhar em superfícies muito espelhadas/lisas (sinaliza NOK).
- A golden é uma **única** imagem; quanto mais representativa, melhor.

**Roadmap (ver [arquitetura_definitiva.md](../arquitetura_definitiva.md)):**

| Fase | Entrega |
|---|---|
| **1 (atual)** | Presença de hastes (golden + alinhamento + ROI) |
| 2 | Metrologia (ângulo/comprimento/retidão) como novo módulo |
| 3 | Anomalia de hastes (ML, anomalib) |
| 4 | Câmera 2 + integração + HMI completa |
| 6–8 | Solda: imageamento dedicado → anomalia → supervisionado |

---

## 19. Diagrama de classes geral

```mermaid
classDiagram
    class Station {
        +dict sources
        +dict modules_by_camera
        +StationStateMachine sm
        +ResultLogger logger
        +open()
        +close()
        +capture_and_inspect() InspectionOutcome
        +inspect_image(img, cam) InspectionOutcome
        +reload_modules()
    }
    class StationStateMachine {
        +State state
        +process(Part) Decision
    }
    class InspectionModule {
        <<abstract>>
        +str name
        +inspect(Frame) ModuleResult
    }
    class RodPresenceModule {
        +RodPresenceConfig cfg
        +ROIPresenceDetector detector
        +inspect(Frame) ModuleResult
    }
    class ROIPresenceDetector {
        +ndarray reference
        +list~ROI~ rois
        +load(dir)
        +align(frame) ndarray
        +detect(frame) DetectionResult
        +annotate(result) ndarray
    }
    class FrameSource {
        <<abstract>>
        +capture() Frame
    }
    class ResultLogger {
        +log(part_id, Decision, imgs)
    }

    Station --> StationStateMachine
    Station --> FrameSource
    Station --> ResultLogger
    StationStateMachine --> InspectionModule
    InspectionModule <|-- RodPresenceModule
    RodPresenceModule --> ROIPresenceDetector
```

---

*Fase 1 entregue: presença de hastes por visão clássica com alinhamento, HMI de
operador com trigger, e arquitetura modular pronta para evoluir até metrologia,
anomalia e inspeção de solda.*
