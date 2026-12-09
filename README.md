# TerraFM-Temporal

Projeto 2 de RNAP 2026/2 (UnB). O projeto fiscaliza a restauração de APPs no Conservador das Águas, em Extrema (MG), com séries temporais Sentinel-2 do Brazil Data Cube (BDC, coleção `S2-16D-2`). O pipeline tem quatro partes:

1. TerraFM-B congelado como encoder de cada data;
2. cabeça temporal com Mamba de camada única e codificação do dia real da aquisição;
3. decodificador a 10 m;
4. mapa anual de floresta de 2017 a 2025, ano de início e idade da regeneração e indicador por APP (imóvel do CAR).

O escopo, as fases e as decisões estão em `docs/PLANO_IMPLEMENTACAO.md`, e os planos de cada fase, em `docs/superpowers/plans/`. Este README não traz resultados. Os números estão nas tabelas de `outputs/tables/` e no artigo (`article/`).

Repositório: https://github.com/Jibabk/ProjetoFinalRNAP_UnB2026

## Requisitos

São duas máquinas, cada uma com o conda env `rnap` (Python 3.11):

| Máquina | Sistema | Arquivo do env | PyTorch |
|---|---|---|---|
| GTX 1650 (4 GB) | Windows nativo | `environment.yml` | 2.14.1+cu126 |
| RTX 5050 (8 GB, sm_120) | WSL2 / Ubuntu 24.04 | `environment-cu130.yml` | 2.14.1+cu130 |

- Na RTX 5050, o env já define `TORCH_DISABLE_NATIVE_JIT=1`, porque não há compilador C para o Triton. A build `cu126` não roda nessa placa. Deixe o repositório e `data/` no disco do Linux, não em `/mnt/c`.
- O Mamba usa `mambapy` (PyTorch puro) nas duas máquinas.
- Cada máquina calcula o próprio `data/` com os scripts, e os dados podem diferir entre elas. As tabelas não misturam rodadas das duas máquinas. As tabelas do artigo são da RTX 5050.

Criação do ambiente:

```bash
conda env create -f environment.yml          # GTX 1650
conda env create -f environment-cu130.yml    # RTX 5050
conda run -n rnap --no-capture-output pip install -e . --no-deps
```

No terminal interativo, use `conda activate rnap`.

Entradas que não vêm dos scripts:

- **SICAR:** o pacote da camada de APP de Extrema, baixado à mão do CAR, em GPKG, em `data/raw/sicar/` (PLANO §3.5).
- **MapBiomas Coleção 11:** sai pelo Google Earth Engine. Autentique o GEE e defina o projeto com `earthengine set_project`. A variável `EE_PROJECT`, se existir, tem precedência.

## Caminhos e configuração

Todos os caminhos vêm dos YAML de `configs/`, relativos à raiz do repositório. Nenhum script usa caminho absoluto.

- `configs/data.yaml`: BDC, bandas, MapBiomas, APP e a seção `paths` (dados, logs, rodadas, tabelas, figuras);
- `configs/aoi.yaml`: áreas `mini` (1 recorte × 1 ano, para teste) e `extrema`;
- `configs/model/*.yaml`: TerraFM (`terrafm.yaml`), modelo proposto (`p_mamba.yaml`), variantes e baselines;
- `configs/train.yaml`, `configs/probe.yaml`, `configs/analysis.yaml`: treino, sondagem de sanidade e análise da F5;
- `configs/data_gold50.yaml`: cópia do `data.yaml` para a amostra de 50 pontos de referência (PLANO §3.4);
- `configs/paper.yaml`: tabelas e figuras copiadas para o artigo.

Rode tudo primeiro no `mini` e só depois em `extrema`. Os comandos longos rodam em segundo plano, com log em `outputs/logs/`.

## Ordem dos scripts

Os comandos rodam na raiz do repositório. Antes do primeiro, crie a pasta de logs com `mkdir -p outputs/logs`. `<P>`, `<B3>` etc. são pastas de rodada em `outputs/runs/`. No WSL, um shell não interativo (`bash -lc`) pode não ter o `conda` no PATH; nesse caso, use o caminho completo (por exemplo, `~/miniforge3/bin/conda run ...`).

### F0: pesos do TerraFM-B

```bash
conda run -n rnap --no-capture-output python scripts/00_download_weights.py --config configs/model/terrafm.yaml > outputs/logs/f0_weights.log 2>&1
```

### F1: dados

```bash
# Cubo Sentinel-2 do BDC (mini, depois Extrema)
conda run -n rnap --no-capture-output python -u scripts/01_download_bdc.py --aoi mini > outputs/logs/f1_bdc_mini.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/01_download_bdc.py --aoi extrema > outputs/logs/f1_bdc_extrema.log 2>&1

# Sub-bacia das Posses e camada de APP
conda run -n rnap --no-capture-output python -u scripts/03_app_layers.py --step posses > outputs/logs/f1_posses.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/03_app_layers.py --step app > outputs/logs/f1_app.log 2>&1

# Rótulos do MapBiomas (GEE)
conda run -n rnap --no-capture-output python -u scripts/02_labels_mapbiomas.py > outputs/logs/f1_labels.log 2>&1
```

`scripts/03b_reference_points.py` sorteia os pontos de referência e não sobrescreve um CSV que já exista. Pelo `CLAUDE.md`, ele **não deve ser rodado na RTX 5050**. As métricas nos pontos de referência usam só a amostra de 50 pontos do PLANO §3.4. Os pontos usados no artigo já foram sorteados e estão fora do git (ver "Pontos de referência" abaixo).

### F2: tokens do TerraFM e sondagem de sanidade

```bash
conda run -n rnap --no-capture-output python -u scripts/04_extract_tokens.py --aoi mini > outputs/logs/f2_tokens_mini.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/04_extract_tokens.py --aoi extrema --dates 2024-07-27 > outputs/logs/f2_tokens_probe_date.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/05_sanity_probe.py > outputs/logs/f2_probe.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/04_extract_tokens.py --aoi extrema > outputs/logs/f2_tokens_extrema.log 2>&1
```

### F3: modelo proposto (P) e baseline B3

```bash
conda run -n rnap --no-capture-output python -u scripts/05b_annual_features.py --aoi mini > outputs/logs/f3_annual_mini.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/05b_annual_features.py --aoi extrema > outputs/logs/f3_annual_extrema.log 2>&1

conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_mamba.yaml --aoi mini --epochs 2 > outputs/logs/f3_train_p_mini.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_mamba.yaml --aoi extrema > outputs/logs/f3_train_p.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/b3.yaml --aoi extrema > outputs/logs/f3_train_b3.log 2>&1

conda run -n rnap --no-capture-output python -u scripts/07_evaluate.py --run <P> --run <B3> --split test --table f3_p_vs_b3 > outputs/logs/f3_eval_test.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/07_evaluate.py --run <P> --run <B3> --split val --table f3_p_vs_b3_val > outputs/logs/f3_eval_val.log 2>&1
```

### F4: baselines

```bash
conda run -n rnap --no-capture-output python -u scripts/05c_pixel_samples.py --aoi mini > outputs/logs/f4_pixel_mini.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/05c_pixel_samples.py --aoi extrema > outputs/logs/f4_pixels_extrema.log 2>&1

conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_ltae.yaml --aoi extrema > outputs/logs/f4_train_p_ltae.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/b2.yaml --aoi extrema > outputs/logs/f4_train_b2.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/b1.yaml --aoi extrema > outputs/logs/f4_train_b1.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/ref_mapbiomas.yaml --aoi extrema > outputs/logs/f4_train_ref.log 2>&1

# P e B3 entram com --from-eval (não são preditos de novo); repita com --split val --table f4_val
conda run -n rnap --no-capture-output python -u scripts/07_evaluate.py --from-eval <P> --from-eval <B3> --run <P-LTAE> --run <B2> --run <B1> --run <Ref> --split test --table f4_test > outputs/logs/f4_eval_test.log 2>&1
```

### F5: análise

```bash
# Unidades de APP (imóveis do CAR nas Posses)
conda run -n rnap --no-capture-output python -u scripts/03_app_layers.py --step app_units > outputs/logs/f5_app_units.log 2>&1

# Ablações e sementes extras
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_mamba_a1_nominal.yaml --aoi extrema > outputs/logs/f5_train_a1_nominal.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_mamba_a1_nodate.yaml --aoi extrema > outputs/logs/f5_train_a1_nodate.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_mamba_a3_keep.yaml --aoi extrema > outputs/logs/f5_train_a3_keep.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_mamba.yaml --aoi extrema --seed 2027 > outputs/logs/f5_train_p_s2027.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_mamba.yaml --aoi extrema --seed 2028 > outputs/logs/f5_train_p_s2028.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/b3.yaml --aoi extrema --seed 2027 > outputs/logs/f5_train_b3_s2027.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/b3.yaml --aoi extrema --seed 2028 > outputs/logs/f5_train_b3_s2028.log 2>&1

# Avaliação das rodadas novas (troque test por val para as tabelas *_val)
conda run -n rnap --no-capture-output python -u scripts/07_evaluate.py --from-eval <P> --from-eval <P-LTAE> --run <A1 nominal> --run <A1 nodate> --run <A3 keep> --split test --table f5_ablations_test > outputs/logs/f5_eval_ablations_test.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/07_evaluate.py --run <P 2027> --run <P 2028> --run <B3 2027> --run <B3 2028> --split test --table f5_seeds_test > outputs/logs/f5_eval_seeds_test.log 2>&1

# Tabela final (média ± desvio das sementes), relatório por APP, sensibilidade do início e figuras
conda run -n rnap --no-capture-output python -u scripts/07c_final_table.py --group p_mamba=<P>,<P 2027>,<P 2028> --group b3=<B3>,<B3 2027>,<B3 2028> --group p_ltae=<P-LTAE> --group b2=<B2> --group b1=<B1> --group ref_mapbiomas=<Ref> --split test --table f5_final_test > outputs/logs/f5_final_test.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/08_app_report.py --run <pasta> [--run <pasta> ...] --table f5_app > outputs/logs/f5_app_report.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/07b_onset_sensitivity.py --run <pasta> [--run <pasta> ...] --split test --table f5_onset_k > outputs/logs/f5_onset_k.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/09_figures.py --app-report <pasta do app_report> > outputs/logs/f5_figures.log 2>&1
```

O `08_app_report.py` cria uma pasta `outputs/runs/<data>_app_report/`, que é a entrada do `09_figures.py`.

### Pontos de referência (PLANO §3.4)

A interpretação dos pontos foi feita fora dos scripts, e os arquivos dela (`outputs/gold_interpretacao/`, `data/gold1/`) não são versionados. Por isso, esta etapa não se refaz só a partir do repositório. Os scripts de apoio são:

```bash
# KML dos pontos cegos, conferência e junção da cópia cega (--step kml | check | merge)
conda run -n rnap --no-capture-output python -u scripts/03c_reference_blind.py --step merge --sample --config configs/data_gold50.yaml
# Fichas RGB anuais dos pontos cegos
conda run -n rnap --no-capture-output python -u scripts/03d_reference_chips.py --ids B001 B002
```

Depois da junção, a avaliação nos pontos usa `--gold` com `--from-eval` nas rodadas da tabela final, e a tabela agregada usa os mesmos grupos, sempre com `configs/data_gold50.yaml`:

```bash
conda run -n rnap --no-capture-output python -u scripts/07_evaluate.py --config configs/data_gold50.yaml --gold --from-eval <pasta> [--from-eval <pasta> ...] --split test --table f6_gold50_test > outputs/logs/f6_gold50_eval_test.log 2>&1
conda run -n rnap --no-capture-output python -u scripts/07c_final_table.py --config configs/data_gold50.yaml --group <nome>=<pasta>[,<pasta>...] [...] --split test --table f6_final_gold50_test > outputs/logs/f6_final_gold50_test.log 2>&1
```

### F6: ativos do artigo

```bash
conda run -n rnap --no-capture-output python scripts/10_paper_assets.py --config configs/paper.yaml
```

Converte as tabelas listadas em `configs/paper.yaml` para LaTeX (`article/tables/`) e copia as figuras para `article/figures/`.

## Saídas

Nada disso é versionado (`data/`, `outputs/`, `*.pth` e `*.zarr` estão no `.gitignore`).

- `data/`: cubo, tokens, rótulos, camadas vetoriais, divisão em `train`/`val`/`test` e pesos (`data/weights/`);
- `outputs/runs/<AAAAMMDD-HHMM>_<nome>/`: uma pasta por rodada, com `config.yaml` (semente, hash do commit, `torch_version`, `gpu`, `os`), `metrics.json` e as avaliações (`eval_<split>.json`, `gold_<split>.json`);
- `outputs/tables/`: tabelas de resultado (`f3_*`, `f4_*`, `f5_*`, `f6_*`); as tabelas de resultado declaram a máquina numa coluna ou no rodapé;
- `outputs/figures/`: figuras do artigo;
- `outputs/logs/`: logs dos comandos longos.

O artigo fica em `article/` (as tabelas e figuras de lá são cópias geradas pelo `10_paper_assets.py`), e os slides ficam em `slides/`.

## Testes

```bash
conda run -n rnap --no-capture-output python -m pytest tests -q
```

Marcadores (definidos em `pyproject.toml`):

- `network`: acessa a internet (STAC e COGs do BDC);
- `weights`: precisa de `data/weights/TerraFM-B.pth`;
- `gpu`: precisa de CUDA.

Sem rede, acrescente `-m "not network"`; sem GPU, `-m "not gpu"`; sem os dois, um só `-m "not network and not gpu"` (com dois `-m`, o pytest usa só o último). Os testes de aceite das fases (`tests/test_f*_real.py`) e a guarda de números do texto (`tests/test_paper_numbers.py`) leem `data/` e `outputs/`, que não são versionados. Num clone sem esses dados, o `test_f1_real.py` e o `test_paper_numbers.py` são pulados, mas os de F2 a F5 falham; eles têm o marcador `weights`, então acrescente `-m "not weights"` (ou junte-o aos outros, por exemplo `-m "not network and not gpu and not weights"`) até rodar o pipeline.

## Licenças

O código do TerraFM (`src/terrafm_temporal/encoders/third_party/terrafm.py`, copiado sem alterações do commit `e245c347` de `github.com/mbzuai-oryx/TerraFM`) e os pesos (`huggingface.co/MBZUAI/TerraFM`) são MIT. Os trechos do DINO nesse código são Apache-2.0. A licença acompanha o código em `src/terrafm_temporal/encoders/third_party/LICENSE`.
