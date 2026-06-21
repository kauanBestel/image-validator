# Arquitetura Definitiva — Sistema de Inspeção Visual de Hastes e Soldas

> Arquitetura de produção para uma **estação de inspeção estática** com **duas câmeras**, que decide **OK / NOK** para peças com hastes projetadas. Abordagem **híbrida**: visão clássica onde o problema é determinístico (contagem, geometria) e **machine learning** onde é variável e sutil (anomalias, qualidade de solda). Projetada para evoluir até inspeção de solda de alta precisão.

---

## Índice

1. [Contexto e requisitos](#1-contexto-e-requisitos)
2. [Filosofia de arquitetura (híbrida)](#2-filosofia-de-arquitetura-híbrida)
3. [Visão geral / fluxo físico](#3-visão-geral--fluxo-físico)
4. [Camada física / hardware](#4-camada-física--hardware)
5. [Estratégia das duas câmeras](#5-estratégia-das-duas-câmeras)
6. [Técnicas de detecção por defeito](#6-técnicas-de-detecção-por-defeito)
7. [Arquitetura de software](#7-arquitetura-de-software)
8. [Arquitetura de ML / inferência](#8-arquitetura-de-ml--inferência)
9. [Inspeção de solda — roadmap de evolução](#9-inspeção-de-solda--roadmap-de-evolução)
10. [Arquitetura de dados](#10-arquitetura-de-dados)
11. [MLOps e ciclo de vida dos modelos](#11-mlops-e-ciclo-de-vida-dos-modelos)
12. [Fusão e decisão](#12-fusão-e-decisão)
13. [Integração com a linha (OT)](#13-integração-com-a-linha-ot)
14. [HMI / operador](#14-hmi--operador)
15. [Infraestrutura e deploy (fleet)](#15-infraestrutura-e-deploy-fleet)
16. [Observabilidade e confiabilidade](#16-observabilidade-e-confiabilidade)
17. [Segurança](#17-segurança)
18. [Validação e aceitação](#18-validação-e-aceitação)
19. [Roadmap em fases](#19-roadmap-em-fases)
20. [Riscos e mitigações](#20-riscos-e-mitigações)
21. [Resumo do stack](#21-resumo-do-stack)

---

## 1. Contexto e requisitos

**Objetivo:** inspecionar peças com hastes projetadas para fora numa **estação estática** — a peça é colocada num suporte preparado (**nest / gabarito**) e a **aplicação dispara a captura** das **duas câmeras** em ângulos complementares (necessários pelo ângulo das hastes). A peça **não** está em esteira em movimento.

**Inspeções:**
1. Ausência de hastes (contagem)
2. Anomalia geométrica das hastes (entortada, deformada, comprimento errado)
3. **Qualidade das soldas das hastes** — alvo de alta precisão (ver seção 9)

**Requisitos não-funcionais (definir números com o cliente):**

| Atributo | Referência | Observação |
|---|---|---|
| Tempo de ciclo | ritmo do operador (ex.: alguns s/peça) | Peça estática → sem pressão de esteira |
| Taxa de escape (FAR) | ex.: ≤ 0,1% | Defeito que passa — o mais crítico, sobretudo em solda |
| Falso-reprovado (FRR) | ex.: ≤ 1% | Peça boa rejeitada — desperdício |
| Disponibilidade | ex.: ≥ 99% | Estação não pode travar a produção |
| Rastreabilidade | 100% das peças logadas | Requisito de auditoria |

---

## 2. Filosofia de arquitetura (híbrida)

A regra de ouro: **usar a ferramenta certa para cada defeito.**

| Natureza do problema | Abordagem | Exemplos neste projeto |
|---|---|---|
| Determinístico, mensurável, regra clara | **Visão clássica (OpenCV)** | Contar hastes, medir ângulo/comprimento/retidão |
| Variável, sutil, difícil de descrever em regra | **Machine learning** | Qualidade de solda, anomalias não-especificadas das hastes |

- A visão clássica é **explicável, sem treino e robusta** — ideal onde a feature é bem definida.
- O ML (sobretudo **detecção de anomalia**) aprende o "normal" e pega o que regra nenhuma captura — indispensável para solda.
- O sistema é **modular**: cada defeito é um módulo independente, e cada câmera é processada em paralelo, com **fusão só na decisão**.

---

## 3. Visão geral / fluxo físico

```mermaid
flowchart LR
    OP[Operador coloca peca no nest] --> PR[Presenca no gabarito / botao]
    PR -->|trigger por software| APP[Aplicacao na estacao]
    APP --> C1[Camera 1 - angulo A]
    APP --> C2[Camera 2 - angulo B]
    APP --> WLD[Captura dedicada de solda]
    L1[Iluminacao controlada] -.-> C1
    L2[Iluminacao controlada] -.-> C2
    C1 --> APP
    C2 --> APP
    WLD --> APP
    APP -->|OK/NOK + motivo| HMI[HMI: resultado ao operador]
    APP -.opcional.-> PLC[Sinal PLC / torre de luz / log]
    APP -.telemetria.-> CLOUD[Backend em nuvem]
```

**Princípios:** decisão **local** (offline-capable); **híbrido** clássico+ML; **nest** garantindo pose repetível.

---

## 4. Camada física / hardware

> Iluminação e óptica fazem o trabalho pesado — em hastes e, ainda mais, em solda.

### Câmeras
- **GigE/USB3 Vision (GenICam).** Peça estática → **global shutter não é obrigatório** (rolling shutter serve); priorize resolução e baixo ruído.
- Resolução tal que a menor feature crítica (haste fina, defeito de solda) ocupe ≥ 3–5 px.

### Lentes
- **Lente telecêntrica** na câmera de **metrologia das hastes** (remove erro de perspectiva → medida px→mm estável).
- Lente padrão nas demais.

### Iluminação
- **Backlight (contraluz)** nas hastes → silhueta limpa para contagem e geometria.
- **Iluminação controlada e constante** (peça parada; sem necessidade de strobe para congelar movimento). O essencial é exposição **constante** entre capturas.
- **Para solda (ver seção 9):** iluminação multi-ângulo / dome / coaxial e, possivelmente, perfilometria a laser — uma **captura dedicada** com óptica e luz otimizadas para o cordão.

### Mecânica
- **Nest / gabarito** posicionando a peça sempre na mesma pose → **ROIs fixas** e detecção muito mais robusta. É o item mais importante da estação.
- Montagem rígida; cortina/cobertura contra luz ambiente variável.

### Disparo da captura
- **Trigger por software:** a aplicação dispara as câmeras quando a peça é detectada no nest (sensor de presença) ou por **botão**. Sem sensor de linha.

### Compute (edge)
- **IPC industrial + GPU** ou **NVIDIA Jetson Orin** — agora **recomendado com GPU**, pois os modelos de ML (anomalia/segmentação de solda) precisam de aceleração.
- NIC dedicada para as câmeras GigE.

---

## 5. Estratégia das duas câmeras

| Abordagem | Como funciona | Recomendação |
|---|---|---|
| **Independente + fusão na decisão** | Cada câmera roda os módulos; NOK se qualquer uma reprovar | ✅ Começar aqui |
| **Estéreo 3D calibrado** | Reconstrução 3D do par calibrado | Se precisar medir hastes em 3D real |

- **Câmera 1 (topo, telecêntrica):** conta hastes e mede geometria no plano.
- **Câmera 2 (lateral/oblíqua):** pega entortamento no eixo cego da câmera de topo.
- A inspeção de solda pode reutilizar essas vistas ou ter **imageamento próprio** (seção 9).

---

## 6. Técnicas de detecção por defeito

| Inspeção | Abordagem | Treino necessário |
|---|---|---|
| **Ausência de hastes** | Clássico: ROIs + threshold (Otsu) + contagem de blobs no backlight. YOLO se a cena variar. | Não (clássico) |
| **Anomalia geométrica** | Clássico: ajuste de eixo (`fitLine`/PCA), mede ângulo/comprimento/retidão com tolerâncias. **Anomalia (ML)** como reforço para desvios não-especificados. | Não (clássico) / só bons (anomalia) |
| **Qualidade da solda** | **ML:** detecção de anomalia (treina só com soldas boas) → segmentação/detecção supervisionada conforme acumula defeitos. Ver seção 9. | Só bons → depois rotulados |

> **Hastes** vivem bem no clássico (geometria determinística). **Solda** é território de ML — é o que justifica trazer o aprendizado de volta.

---

## 7. Arquitetura de software

```mermaid
flowchart TD
    subgraph ACQ_L[Aquisicao]
        ACQ[Servico de Aquisicao] --> Q[(Fila de frames)]
    end
    subgraph PROC[Modulos de inspecao]
        Q --> PRE[Pre-proc / Calibracao / ROI]
        PRE --> MA[Contagem de hastes - classico/YOLO]
        PRE --> MB[Metrologia de hastes - classico]
        PRE --> MC[Anomalia de hastes - ML opcional]
        PRE --> MD[Qualidade de solda - ML]
    end
    MA --> FUS[Fusao e Decisao]
    MB --> FUS
    MC --> FUS
    MD --> FUS
    FUS --> ACT[Acao: HMI / PLC opcional]
    FUS --> LOG[(Banco + imagens; NOK sempre)]
    LOG --> SYNC[Sync nuvem store-and-forward]
```

### Estação como máquina de estados

```mermaid
stateDiagram-v2
    [*] --> Ocioso
    Ocioso --> Capturando: peca no nest / botao
    Capturando --> Analisando: imagens prontas
    Analisando --> Decidindo: resultados dos modulos
    Decidindo --> Aprovado: OK
    Decidindo --> Reprovado: NOK
    Aprovado --> Ocioso
    Reprovado --> Ocioso: peca segregada
    Analisando --> Erro: falha camera / luz / modelo
    Erro --> Ocioso: recuperacao
```

### Sequência por peça

```mermaid
sequenceDiagram
    participant OP as Operador
    participant APP as Aplicacao
    participant CAM as Cameras + solda
    participant ML as Inferencia ML
    participant HMI as HMI
    OP->>APP: coloca peca / aciona
    APP->>CAM: dispara capturas
    CAM->>APP: imagens
    APP->>APP: classico (contagem + metrologia)
    APP->>ML: imagens de solda / anomalia
    ML->>APP: scores + heatmap
    APP->>APP: fusao -> OK/NOK
    APP->>HMI: resultado + motivo + heatmap
    OP->>OP: segrega peca se NOK
```

**Padrões:** serviço modular em container; fila desacoplando aquisição da inferência; configuração externalizada e versionada (ROIs, nº de hastes, tolerâncias, thresholds de modelo); watchdog.

---

## 8. Arquitetura de ML / inferência

- **Treino:** PyTorch, via **`anomalib`** (PatchCore / EfficientAD / PaDiM) para anomalia, e **Ultralytics YOLO** / **U-Net** para detecção/segmentação supervisionada.
- **Otimização de inferência na borda:** export para **ONNX** → **TensorRT** (GPU/Jetson) ou **OpenVINO** (CPU Intel). Mantém a inferência dentro do orçamento de tempo.
- **Serving:** in-process; **NVIDIA Triton** se houver muitos modelos/estações.
- **Calibração:** intrínseca por câmera; escala px→mm na câmera de metrologia (reforçada pela telecêntrica).

---

## 9. Inspeção de solda — roadmap de evolução

> O módulo de maior valor e maior dificuldade. Ficar **muito bom** em solda depende de três alavancas, em ordem de impacto.

### 9.1 Por que é difícil
Defeitos variados e sutis (trinca, porosidade, falta de fusão/penetração, mordedura, respingo, solda fria); superfície **especular**; aparência boa já varia muito; e **defeitos internos não aparecem** numa câmera 2D comum.

### 9.2 Alavanca 1 — Imageamento (a mais importante)
O maior ganho vem de *como* se fotografa a solda. Casar a modalidade ao defeito:
- **Iluminação multi-ângulo / photometric stereo** — luz de várias direções reconstrói a microtopografia; faz trincas superficiais e mordedura saltarem. Alto retorno para defeitos de superfície.
- **Perfilometria a laser (luz estruturada)** — perfil 3D do cordão (altura, largura, garganta, mordedura). Mede defeitos geométricos diretamente.
- **Defeitos internos** (porosidade/penetração): exigem **raio-X / radiografia** (padrão-ouro) ou **termografia ativa** — câmera nenhuma resolve. Atenção: raio-X implica segurança radiológica e é um subsistema à parte.

> Decisão-chave: *quais defeitos o cliente exige detectar?* Isso define a modalidade. Câmera 2D sob luz chapada é o setup mais fraco para solda.

### 9.3 Alavanca 2 — Algoritmos (progressão)

```mermaid
flowchart LR
    A[Anomalia: treina so com soldas boas] --> B[Sinaliza desvios]
    B --> C[Acumula e rotula defeitos reais]
    C --> D[Segmentacao/Deteccao supervisionada: U-Net / YOLO]
    D --> E[Hibrido: anomalia sinaliza + classificador tipifica defeito]
```

- **Anomalia primeiro** (anomalib): treina só com soldas boas, pega qualquer desvio — ideal quando você não tem todos os tipos de defeito.
- **Supervisionado depois:** U-Net segmenta porosidade/trinca pixel a pixel; YOLO localiza defeitos discretos.
- **Híbrido:** anomalia sinaliza, classificador diz *qual* defeito (feedback acionável).

### 9.4 Alavanca 3 — Dados (o verdadeiro diferencial)
- **Arquive imagens de solda desde já** — mesmo antes do módulo existir. Toda peça inspecionada pelas hastes, fotografe também as soldas com bom imageamento.
- **Produza defeitos de propósito** com soldador/engenheiro (corrente errada, contaminação, gap) → verdade de campo. Use **ISO 6520** (classificação) e **ISO 5817** (níveis de aceitação).
- **Rotulagem por inspetor de solda qualificado** — gargalo e diferencial.
- **Active learning:** inspetor confirma casos de fronteira → re-treino contínuo.

### 9.5 Validação de solda
- Correlacionar resultado da visão com **raio-X ou corte metalográfico** numa amostra → FAR/FRR reais.
- Se as soldas forem **estruturais/de segurança**, pode haver exigência normativa que a visão sozinha não satisfaz — aí o raio-X não é opcional.

---

## 10. Arquitetura de dados

```mermaid
flowchart LR
    INSP[Inspecao] --> RB[Ring buffer local de imagens]
    INSP --> MDB[(Metadados: resultado, scores, timestamp, serial)]
    RB -->|NOK sempre + amostra OK + todas as soldas| ARCH[Arquivamento]
    MDB --> ARCH
    ARCH --> SYNC[Sync incremental]
    SYNC --> LAKE[(Data lake na nuvem)]
    LAKE --> RETRAIN[Conjuntos de re-treino]
```

- **Imagens:** toda peça NOK retida + amostragem de OK + **todas as imagens de solda** (para construir o dataset cedo). Política de retenção definida.
- **Metadados:** SQLite/PostgreSQL (ou TimescaleDB para séries de yield/scores).
- **Versionamento de dados:** **DVC** para datasets reprodutíveis.
- **Privacidade:** segregação por cliente (tenant) + retenção acordada.

---

## 11. MLOps e ciclo de vida dos modelos

```mermaid
flowchart LR
    COL[Coleta de imagens] --> LBL[Rotulagem / Active Learning]
    LBL --> TRN[Treino: anomalib / YOLO / U-Net]
    TRN --> VAL[Validacao: FAR/FRR, Gauge R&R, ground truth raio-X]
    VAL --> EXP[Export ONNX -> TensorRT/OpenVINO]
    EXP --> SHD[Shadow mode na estacao]
    SHD --> DEP[Deploy OTA versionado]
    DEP --> MON[Monitor de drift]
    MON --> COL
```

- **Registro de modelos:** **MLflow** (versão, métricas, threshold associado).
- **Shadow mode:** modelo novo roda em paralelo **sem agir** antes de ser promovido — reduz risco no cliente.
- **Active learning:** operador/inspetor rotula casos de fronteira pela HMI.
- **Drift:** monitorar distribuição de scores e condições (iluminação, lote/variante) → re-treino ou alerta.
- **Rollback:** toda implantação OTA é versionada e reversível.

---

## 12. Fusão e decisão

- `OK` ⟺ todas as hastes presentes **E** dentro de tolerância **E** soldas aprovadas, em **ambas** as vistas.
- Qualquer reprovação em qualquer câmera/módulo ⇒ `NOK`.
- Thresholds calibrados de forma **conservadora** (custo de escape ≫ custo de falso-reprovado), sobretudo em solda.
- Registrar **qual** módulo/câmera reprovou + heatmap (diagnóstico).

---

## 13. Integração com a linha (OT)

> Estação estática → resultado é primariamente **mostrado ao operador**, que separa a peça NOK. Integração com PLC/automação é **opcional**.

- **Sinalização simples:** torre de luz verde/vermelha pela aplicação.
- **Protocolo (se houver automação):** OPC-UA / Modbus TCP / EtherNet/IP / PROFINET.
- **Rastreabilidade:** vincular resultado ao serial/lote, se disponível.
- **Separação OT/IT** se conectar à rede do cliente.

---

## 14. HMI / operador

- Imagens anotadas das câmeras + **heatmap de anomalia** (solda/hastes); resultado OK/NOK e **motivo** (qual haste, qual medida, qual região de solda).
- Indicadores: yield, OK/NOK, FAR/FRR, tendência de scores.
- Controles com perfil de acesso: start/stop, ajuste de tolerâncias/thresholds (técnico), **marcação de casos para active learning** (inspetor).
- **Stack:** PySide/Qt (nativo) ou React + FastAPI (web).

---

## 15. Infraestrutura e deploy (fleet)

```mermaid
flowchart TB
    subgraph CA[Cliente A]
        E1[Estacao 1]
        E2[Estacao 2]
    end
    subgraph CB[Cliente B]
        E3[Estacao 1]
    end
    E1 --> GWA[Gateway store-and-forward]
    E2 --> GWA
    E3 --> GWB[Gateway store-and-forward]
    GWA --> CLOUD
    GWB --> CLOUD
    subgraph CLOUD[Backend multi-tenant]
        REG[Model Registry / MLflow]
        TEL[Telemetria / Grafana]
        OTA[OTA de software e modelos]
        DLK[(Data Lake)]
        CICD[CI/CD]
    end
```

- **Estação como appliance** containerizado (**Docker**).
- **Gestão de fleet / OTA:** Balena / AWS IoT Greengrass / Azure IoT Edge / k3s — atualizam software **e modelos** em rollout escalonado.
- **Multi-tenancy:** isolamento por cliente. Nuvem **fora** do loop crítico de decisão.

---

## 16. Observabilidade e confiabilidade

- **Métricas:** latência, throughput, yield, saúde de câmera/luz, uso de GPU (Prometheus + Grafana).
- **Health check com golden sample:** valida foco e iluminação periodicamente.
- **Degradação graciosa:** falha de câmera/modelo → sinalizar; **nunca aprovar silenciosamente**.
- Watchdog + logs estruturados.

---

## 17. Segurança

- **Segmentação de rede** (OT/IT); câmeras em sub-rede própria.
- **Hardening do edge**; disco criptografado.
- **Updates assinados** (software e modelos) — evita injeção via OTA.
- **Gestão de segredos** (cofre); **RBAC** e auditoria na HMI.
- **Privacidade:** imagens segregadas por tenant.

---

## 18. Validação e aceitação

- **Golden sample set** (boas e defeituosas conhecidas) para regressão a cada versão.
- **Fabricar defeitos de propósito** — hastes arrancadas/entortadas; soldas com defeito induzido.
- **Metas FAR/FRR** medidas no golden set, por módulo.
- **Gauge R&R (MSA)** para as medições geométricas.
- **Ground truth de solda:** raio-X / corte metalográfico em amostra.
- **FAT/SAT** com critérios objetivos documentados.

---

## 19. Roadmap em fases

| Fase | Entrega |
|---|---|
| **0 — Setup físico** | Câmeras, telecêntrica, backlight, **nest**, disparo por software; coletar peças boas; **começar a arquivar imagens de solda** |
| **1 — Contagem (clássico)** | Ausência de hastes por ROI/blob |
| **2 — Metrologia (clássico)** | Ângulo, comprimento, retidão das hastes |
| **3 — Anomalia de hastes (ML)** | anomalib como reforço para desvios não-especificados |
| **4 — Fusão + integração + HMI** | Decisão, sinalização, interface do operador |
| **5 — Validação** | Golden set, FAR/FRR, Gauge R&R, FAT/SAT |
| **6 — Solda: imageamento** | Multi-ângulo / perfil 3D (/ raio-X se interno) + coleta dirigida de dados |
| **7 — Solda: anomalia (ML)** | Treino só com soldas boas; primeiro detector |
| **8 — Solda: supervisionado** | U-Net/YOLO conforme acumula defeitos rotulados; híbrido sinaliza+tipifica |
| **9 — Fleet / MLOps** | OTA, telemetria, registro de modelos, multi-tenant |

---

## 20. Riscos e mitigações

| Risco | Impacto | Mitigação |
|---|---|---|
| Variação de iluminação | Falsos defeitos | Backlight forte + cobertura; health check com golden sample |
| Haste 3D não vista por uma câmera | Escape (FAR) | Segunda câmera complementar; cobertura validada |
| Posicionamento inconsistente no nest | ROIs desalinham | Gabarito preciso; checagem de pose antes de medir |
| Defeito de solda interno | Escape | Imageamento adequado (raio-X/termografia); não confiar só em 2D |
| Poucos exemplos de defeito de solda | Modelo fraco | Anomalia (treina com bons) + fabricação dirigida + active learning |
| Drift (novo lote/variante) | Queda de acurácia | Monitor de drift + re-treino + shadow mode |
| Threshold mal calibrado | FAR/FRR alto | Calibração no golden set; viés conservador em solda |
| Falha de câmera/modelo | Parada ou escape | Health checks + degradação graciosa + alarme |

---

## 21. Resumo do stack

| Camada | Tecnologia |
|---|---|
| Linguagem | Python |
| Visão clássica | OpenCV, NumPy |
| Detecção/segmentação | Ultralytics YOLO, U-Net |
| Anomalia | anomalib (PatchCore / EfficientAD / PaDiM) |
| Treino | PyTorch |
| Otimização de inferência | ONNX → TensorRT (GPU/Jetson) / OpenVINO (CPU Intel) |
| Serving (opcional) | NVIDIA Triton |
| Câmeras | GigE/USB3 Vision (GenICam); SDK Basler pylon / FLIR Spinnaker |
| Imageamento de solda | Multi-ângulo / photometric stereo, perfilometria a laser, raio-X/termografia (se interno) |
| Lentes | Telecêntrica (metrologia) + padrão |
| Compute edge | IPC + GPU ou Jetson Orin |
| Integração OT | OPC-UA / Modbus TCP / EtherNet/IP / PROFINET (opcional) |
| HMI | PySide/Qt ou React + FastAPI |
| Banco local | SQLite / PostgreSQL / TimescaleDB |
| Versionamento de dados | DVC |
| Registro de modelos | MLflow |
| Containers/fleet | Docker + Balena / AWS IoT Greengrass / Azure IoT Edge / k3s |
| Observabilidade | Prometheus + Grafana |
| Nuvem | AWS / Azure / GCP (registro, telemetria, OTA, data lake) |

---

*Filosofia: visão clássica para o determinístico (hastes), machine learning para o variável e sutil (solda, anomalias). O ML está presente da anomalia de hastes à inspeção de solda de alta precisão, com MLOps completo para evoluir com segurança em ambiente de cliente.*
