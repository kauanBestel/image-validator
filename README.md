# image-validator

Estacao de inspecao visual de hastes e soldas — decide **OK / NOK** para pecas
com hastes projetadas. Abordagem **hibrida**: visao classica (OpenCV) onde o
problema e deterministico (contagem, geometria) e machine learning onde e
variavel e sutil (anomalias, qualidade de solda).

A arquitetura de producao completa esta em [arquitetura_definitiva.md](arquitetura_definitiva.md).
Este repositorio comeca pelo **walking skeleton**: uma fatia vertical fina que
atravessa todas as camadas e roda ponta a ponta.

## Estado atual (walking skeleton — Fase 1)

```
aquisicao -> ROI / pre-proc -> modulo(s) -> fusao -> decisao -> log + HMI
```

- **Aquisicao** desacoplada do hardware: `FrameSource` com `FileFrameSource`
  (le imagens de uma pasta). Troca-se por uma fonte GenICam quando a camera
  chegar, sem mexer no pipeline.
- **Modulo** implementado: `rod_count` — contagem de hastes por
  ROI + threshold (Otsu) + contagem de blobs.
- **Fusao/decisao**: NOK se qualquer modulo/camera reprovar (vies conservador).
- **Log**: JSONL com toda peca + imagem anotada (NOK sempre; OK por amostragem).
- **HMI minima**: imagem anotada com caixas, veredito e motivo.

## Estrutura

```
src/inspector/
  acquisition/   FrameSource (arquivo agora, camera depois)
  pipeline/      maquina de estados (Ocioso->Capturando->Analisando->Decidindo)
  modules/       rod_count (Fase 1); proximos: metrologia, anomalia, solda
  fusion/        decisao OK/NOK + motivos
  io/            log de resultados + imagens
  hmi/           anotacao da imagem
  config.py      carrega config/station.yaml
  main.py        wiring + execucao
config/station.yaml   ROIs, nº de hastes, thresholds (externalizado)
data/samples/cam1/    imagens de entrada (coloque as reais aqui)
scripts/              gerador de amostras sinteticas
tests/                testes do modulo e do pipeline
```

## Como rodar

```bash
# 1) ambiente
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell/CMD)
# source .venv/bin/activate       # Linux/Mac
pip install -e .[dev]

# 2) (opcional) gerar imagens sinteticas para ver rodando ja
python scripts/make_synthetic_samples.py

# 3) rodar a inspecao sobre data/samples/cam1
inspector                          # ou: python -m inspector.main
inspector --show                   # abre janela por peca (precisa de display)

# 4) testes
pytest
```

Resultados (log + imagens anotadas) saem em `output/`.

## Usando suas imagens reais

1. Coloque os arquivos em `data/samples/cam1/`.
2. Ajuste em [config/station.yaml](config/station.yaml):
   - `expected_count`: numero de hastes esperado;
   - `roi`: `[x, y, w, h]` para focar a regiao das hastes (ou `null`);
   - `threshold.invert`: `true` para backlight (hastes escuras), `false` caso contrario;
   - `blob.min_area`/`max_area`: filtra ruido vs. hastes pelo tamanho.
3. Rode `inspector` e confira o `output/`.

## Proximos passos (ver roadmap na arquitetura)

- **Fase 2** — metrologia de hastes (angulo/comprimento/retidao) como novo modulo.
- **Camera 2** — descomentar no YAML; a fusao ja combina as duas vistas.
- **Fase 3+** — anomalia (ML, anomalib) e, depois, qualidade de solda.
- **Hardware** — implementar `GenICamFrameSource` (Basler pylon / FLIR Spinnaker).
