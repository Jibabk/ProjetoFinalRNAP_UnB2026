# F4 — Baselines (B1, B2, P com L-TAE e Ref): plano de implementação

> **Para agentes:** SUB-SKILL OBRIGATÓRIA: use `superpowers:subagent-driven-development` (recomendado; neste projeto, pelo agente `orchestrator`) ou `superpowers:executing-plans` para implementar este plano tarefa a tarefa. Os passos usam caixas (`- [ ]`) para acompanhamento.

**Objetivo:** completar as comparações do §4.4 e a ablação A2 do §4.6. São quatro peças:
- **B1:** limiar clássico sobre a mediana anual de NDVI/NBR;
- **B2:** TempCNN por pixel treinada do zero;
- **P-LTAE (A2):** P com o L-TAE no lugar do Mamba;
- **Ref:** o MapBiomas comparado com os pontos de referência.

Todas são avaliadas com o mesmo `07_evaluate.py` da F3, numa tabela única de `test`. Quando o CSV de referência estiver interpretado, a tabela traz também as métricas nos pontos.

**Arquitetura:**
- **Amostras por pixel para B2 (`data/pixels.py`, `scripts/05c_pixel_samples.py`):**
  - séries anuais de 23 composições × 14 canais (12 bandas em refletância, NDVI e a flag de validade);
  - tiradas do cubo para uma amostra fixa de pixels por recorte de `train` e `val`;
  - gravadas uma vez em `data/pixel_samples/<split>.npz`.
- **Cabeça L-TAE (`models/ltae.py`):** a mesma interface das cabeças da F3 (`[B,T,N,768]` → `[B,Y,N,d]`). Usa atenção com consulta mestra por cabeça, dentro da janela de cada ano, e o mesmo decodificador.
- **TempCNN (`models/baselines.py`) e treino por pixel (`train.py`):** cada par (pixel, ano) é uma amostra. A época é escolhida pela `val`, como na F3.
- **B1 (`models/baselines.py`):** limiar ajustado no `train` sobre o NDVI e o NBR anuais de `data/annual`; o índice é escolhido pela `val`.
- **Ref:** uma "rodada" sem treino cuja predição é o próprio rótulo do MapBiomas.
- **Avaliação (`evaluate.py`):** `predict_split` passa a despachar pelo tipo do modelo (`token`, `pixel`, `threshold`, `ref`), e todos gravam o mesmo `pred_<split>/<id>.zarr`. A tabela ganha as colunas dos pontos de referência.

**Tecnologias:** o env `rnap`, sem dependência nova: torch 2.14.1+cu126, numpy, zarr 3, pandas e scikit-learn.

**Spec:**
- `docs/PLANO_IMPLEMENTACAO.md`: §4.2 (P e Decisões da F3), §4.4 (B1, B2, B3 e Ref), §4.5 (métricas), §4.6 (A2), §5 (estrutura) e §7 (linha da F4);
- `CLAUDE.md`;
- o plano da F3 (`docs/superpowers/plans/2026-12-02-f3-modelos.md`) para as interfaces existentes.

**Fatos verificados pela sessão principal em 03/12/2026** (não redescobrir):
- **Interfaces da F3 (main, `7b69735`):**
  - `TokenDataset(data_cfg, split, aoi, annual)` e `forest_of(i)`;
  - `build_model(model_cfg)`, com `head` ∈ {`mamba`, `mean`};
  - `masked_bce`;
  - `train(model_cfg, data_cfg, train_cfg, aoi, epochs, on_epoch) -> Path`;
  - `evaluate.predict_split`, `split_metrics`, `point_pixels`, `gold_metrics` e `evaluate_run`;
  - `scripts/06_train.py` e `scripts/07_evaluate.py`;
  - `LOG_COLUMNS = ["epoch","train_loss","val_loss","val_bal_acc","val_f1_forest","s"]`;
  - a predição roda em fp32 e falha com logit não finito (R9).
- **Cubo** (`data/cube/<id>.zarr`): `x[207,12,224,224]` uint16 (DN), `valid[207,224,224]` bool, `date[207]` int32 (dias desde 1970-01-01) e `done`. São exatamente 23 composições por ano, de 2017 a 2025. O mini (`data/cube_mini/r050c045.zarr`) tem 23 datas de 2024.
- **Atributos anuais** (`data/annual/<id>.zarr`, 73 completos): `feat[9,14,224,224]` float16, com NDVI no canal 12 e NBR no canal 13. Um pixel sem data válida no ano tem 0 nos 14 canais.
- **Rodadas da F3:** `outputs/runs/20261202-2353_p_mamba` (época 9) e `outputs/runs/20261203-0053_b3` (época 10). No `test`, a tabela é `outputs/tables/f3_p_vs_b3.md`. No GTX 1650, P levou ~205 s/época e B3 ~96 s/época (de `outputs/logs/f3_train_{p,b3}.log`).
- **L-TAE original** (`github.com/VSainteuf/lightweight-temporal-attention-pytorch`, `models/ltae.py`, HEAD `d8f99bd5`, **MIT**):
  - padrões: `n_head=16`, `d_k=8`, `n_neurons=[256,128]`, `dropout=0.2`, `d_model=256`, `T=1000`;
  - entrada: `LayerNorm(in)` → `Conv1d(in, d_model, 1)` → `LayerNorm((d_model, len_max_seq))`;
  - consulta mestra: `Q = Parameter[n_head, d_k]`;
  - chaves: `Linear(d_model, n_head·d_k)`;
  - valores: a própria entrada dividida em `n_head` grupos de `d_model/n_head` canais;
  - atenção: softmax de `q·k/√d_k` no tempo, com dropout de atenção 0,1 fixo no código;
  - saída: concatenação das cabeças → MLP (Linear + BatchNorm1d + ReLU) → dropout → `LayerNorm`;
  - **não tem máscara de padding.**
- **PANGAEA** (`VMarsocci/pangaea-bench`, `pangaea/decoders/ltae.py`, **GPL-3.0**): usa `LTAE2d(positional_encoding=False, in=C, mlp=[C,C], d_model=C)`, com `n_head=16` e `d_k=4`, e tem `pad_mask`. **Não copiar código** (licença GPL); serve só de referência de hiperparâmetros.
- **TempCNN** (Pelletier et al., 2019; repositório `charlotte-pel/temporalCNN`, **GPL-3.0**): a arquitetura principal `Archi_3CONV64_1FC256` tem 3 × (Conv1D 64 filtros, kernel 5 + BN + ReLU + Dropout 0,5) → Flatten → FC 256 (+ BN + ReLU + Dropout 0,5) → saída. O port do BreizhCrops (GPL-3.0) usa outros padrões (kernel 7, 128 filtros). **Não copiar código**; a arquitetura é reimplementada a partir dessa descrição.

**Pré-requisitos (aluno):**
- **P1.** Plano aprovado pelo aluno em 2026-12-03, inclusive as Interpretações e os textos novos no PLANO (Tarefa 7).
- **P2. Branch:** a F4 trabalha na branch `f4-baselines`, criada da `main` em `7b69735` (merge da F3). A branch `c3-referencia` (ferramentas da interpretação cega) segue em paralelo e **não** é pré-requisito: a junção do CSV cego só escreve em `data/gold/` e é feita pela sessão principal; a F4 só lê `pontos_referencia.csv` (decisão do aluno, 2026-12-03).
- **P3. Máquina dos treinos completos:** a mesma escolha da F3 (GTX 1650), salvo decisão contrária depois dos tempos do mini (parada da Tarefa 6).
- **P4. Desenho da A2 — decidido pelo aluno em 2026-12-03: leitura (a).** O §4.6 diz que a versão com L-TAE "equivale ao protocolo do PANGAEA". Há duas leituras:
  - **(a) Isolar o codificador (proposta deste plano):** P-LTAE usa a mesma entrada e a mesma codificação de data de P; muda só o Mamba → L-TAE, com os padrões do L-TAE original (`d_k=8`, MLP + `LayerNorm`). A diferença entre P e P-LTAE fica atribuível ao codificador.
  - **(b) Seguir o PANGAEA:** sem codificação de posição/data (`positional_encoding=False`), `d_k=4`, `mlp=[d,d]` e `GroupNorm(16)` na entrada e na saída. Fica mais próxima do protocolo citado, mas P-LTAE perde a informação de data que P tem, e a A2 passa a misturar codificador e data (que já é a A1).

  Com a escolha (a), a Tarefa 7 registra no §4.6 que a A2 segue o L-TAE original com a data de P, e não o protocolo do PANGAEA.

**Desvios do §5 que a aprovação deste plano autoriza:**
- `src/terrafm_temporal/data/pixels.py` e `scripts/05c_pixel_samples.py`: amostras por pixel de B2;
- `configs/model/b1.yaml` e `configs/model/ref_mapbiomas.yaml`: B1 e Ref como rodadas;
- B1 e a TempCNN ficam em `models/baselines.py`, ao lado de B3, e o treino por pixel fica em `train.py`.

**Interpretações que o aluno aprova junto com o plano:**
- **B2, entrada:** para cada pixel e ano, as 23 composições do ano em ordem de data, com 14 canais: 12 bandas em refletância (DN × 1e-4), NDVI = (B08 − B04)/(B08 + B04) e a flag `valid` (1/0). Um passo inválido tem os 13 primeiros canais em 0 e a flag em 0; não há interpolação. Um ano com número de composições ≠ 23 é erro.
- **B2, arquitetura (Pelletier 2019, reimplementada):** 3 × (`Conv1d`(64, kernel 5, padding 2) + `BatchNorm1d` + `ReLU` + `Dropout(0,5)`) → `Flatten` → `Linear(64·23, 256)` + `BatchNorm1d` + `ReLU` + `Dropout(0,5)` → `Linear(256, 1)`, com um logit. A mesma rede serve a todos os anos; o ano não entra como atributo.
- **B2, amostra de treino:** pixels sorteados (semente 2026) por recorte, entre os que têm rótulo ≠ −1 em pelo menos um ano: 2048 por recorte de `train` e 1024 por recorte de `val`, com os 9 anos de cada pixel. A perda e as métricas ignoram os pares (pixel, ano) com rótulo −1. A época é escolhida pela `bal_acc` sobre a amostra de `val`, e não sobre todos os pixels de `val`, como em P e B3. A avaliação final (`07_evaluate.py`) usa todos os pixels.
- **B2, treino:** BCE com `pos_weight` = nº de 0 / nº de 1 na amostra de `train`; AdamW (lr 1e-3, weight decay 1e-4); lote de 512 pares (pixel, ano); 40 épocas no máximo e paciência 8 (`configs/train.yaml`).
- **B1:** para cada índice (NDVI e NBR, canais 12 e 13 de `data/annual`), o limiar t que maximiza a `bal_acc` em todos os pares (pixel, ano) rotulados de `train`, numa grade de −1 a 1 com passo 0,005; floresta = valor ≥ t. O índice escolhido é o de maior `bal_acc` em `val`. Mesma regra de início da F3 (k=2). **Sem `ruptures`**: o §4.4 o trata como opcional, e esta fase não o implementa.
- **B1, pixel sem dado:** um par (pixel, ano) sem nenhuma data válida tem NDVI = NBR = 0 em `data/annual` e vira "não floresta" para qualquer limiar > 0. O `metrics.json` de B1 registra quantos pares rotulados de `train` e `val` estão nessa situação.
- **P-LTAE (A2), cabeça (leitura (a) de P4):** mesma entrada e mesma codificação de data de P (`Linear(2,d)` sobre sen/cos do dia do ano + `Embedding(9,d)` do ano, §4.2 "Decisões da F3 — P, data"), para que a A2 isole o codificador:
  - entrada: `LayerNorm(768)` → `Linear(768, 128)` (sem a `LayerNorm((d_model, len_max_seq))` do original, que exige comprimento fixo);
  - atenção: `n_head=16`, `d_k=8` (padrão do original), consulta mestra `Q[16,8]`, chaves `Linear(128, 16·8)`, valores = entrada dividida em 16 grupos de 8 canais;
  - softmax **mascarado** aos passos válidos do ano (o original não tem máscara);
  - dropout de atenção 0,1;
  - saída: concatenação (128) → `Linear(128,128)` + `BatchNorm1d` + `ReLU` → `Dropout(0,2)` → `LayerNorm(128)`;
  - ano sem passo válido recebe `empty_year: Parameter[128]`, como em P e B3.

  O decodificador, a perda e o treino são os de P.
- **Ref:** a predição de cada pixel e ano é o rótulo do MapBiomas (classe 3 = 1; demais = 0). O rótulo −1 (sem dado) vira 0, e o `metrics.json` da rodada registra quantos pixels foram tratados assim. Nas métricas por pixel contra o MapBiomas, a linha Ref aparece como "—" (seria 1,0 por construção).
- **Tabela da F4:**
  - colunas: `modelo | rodada | bal_acc | f1_forest | n | ref_bal_acc | ref_f1 | ref_gain_f1 | ref_onset_exact | ref_onset_pm1 | ref_n`;
  - as colunas `ref_*` vêm de `gold_<split>.json`, se existir, e senão de `gold` no `eval_<split>.json`; mostram "—" se `gold` for texto (`not_interpreted`);
  - a tabela da F3 (`f3_p_vs_b3.md`) não é regerada.
- **Rodadas da F3 ficam intactas:** P e B3 não são preditos de novo. Os `eval_*.json` e `pred_*/` deles (gerados em `704f934` e citados no PR #3) não são regravados. A tabela da F4 lê as métricas por pixel deles dos `eval_<split>.json` existentes. Quando o CSV de referência estiver interpretado, as métricas nos pontos de **todas** as rodadas saem das predições já gravadas (`pred_<split>/`) para um arquivo novo, `gold_<split>.json`, sem tocar em `eval_*.json` nem em `pred_*/`.
- **Uma semente (2026)**; sementes extras, A1 e A3 ficam para a F5.

## Restrições globais
**Ambiente e dependências**
- Rode Python com `conda run -n rnap --no-capture-output python -u ...`.
- Nenhuma dependência fora do `environment.yml`.
- Treino e predição em float32 (R9).
- GTX 1650 de 4 GB: `batch_size` = 1 recorte para P-LTAE; para B2, lotes de 512 pares no treino e blocos de 65 536 pares na predição.

**Rede:** a F4 não precisa de rede. Nenhum teste novo leva o marcador `network`.

**Dados e caminhos**
- Os caminhos vêm só de `configs/`. Novas chaves em `configs/data.yaml`: `paths.pixel_samples: data/pixel_samples` e `paths.pixel_samples_mini: data/pixel_samples_mini`.
- Não versione `data/`, `outputs/`, `*.zarr`, `*.npz` nem `*.pth`. Acrescente `*.npz` ao `.gitignore`.
- **Ano de cada passo:** sai de `date`, e não da posição.
- **Teste:** treino, ajuste de limiar e amostragem só abrem `train` e `val`. O `test` só é lido por `evaluate.py`.

**Integridade dos resultados**
- Números de resultado vêm só de arquivos em `outputs/`.
- Toda rodada grava `outputs/runs/<AAAAMMDD-HHMM>_<nome>/` com `config.yaml` (`model` com `kind`, `train`, `aoi`, `seed`, `git_commit` e `git_dirty`) e `metrics.json`. As rodadas treináveis também gravam `train_log.csv` e `model.pth`; B1 grava `params.json`.
- Nenhum hiperparâmetro é ajustado olhando o `test`. A F4 roda **uma** configuração de cada modelo, as deste plano.
- **Parada de divergência:** se a perda virar NaN ou inf, ou se a `val_bal_acc` da melhor época (ou do índice escolhido, em B1) ficar ≤ 0,5, pare e relate, sem mudar hiperparâmetros.

**Idioma, commits e execução**
- Código, identificadores, mensagens de erro e commits em inglês. Comentários e documentação em português.
- Todo commit termina com a linha `Co-Authored-By:` do modelo do implementador.
- Trabalhe na branch `f4-baselines`, sem worktree. Push e merge só com a aprovação explícita do aluno, pela sessão principal.
- Comandos longos rodam em segundo plano, com log em `outputs/logs/<nome>.log` (crie antes com `mkdir -p outputs/logs`). Os scripts imprimem uma linha por unidade de trabalho (recorte ou época), com `flush=True`, e terminam com `DONE`.
- **O implementador pode rodar:** amostras e treinos de fumaça no mini (2 épocas) e a avaliação de rodadas já treinadas. **Não pode (paradas):** as amostras de Extrema e as rodadas completas.

## Foco da revisão
1. **Vazamento do `test`.** A amostragem de B2, o ajuste de B1 e os treinos nunca abrem recortes `test`. Testes: Tarefa 1, `test_samples_never_open_test`; Tarefa 4, `test_threshold_fit_never_opens_test`.
2. **Alinhamento das 23 composições por ano.** Cada janela de B2 tem só datas do próprio ano, em ordem. Testes: Tarefa 1, `test_year_series_groups_by_date_year` e `test_year_series_rejects_wrong_count`.
3. **Passos inválidos.** Em B2, o conteúdo de um passo inválido não pode chegar à rede; em P-LTAE, passos inválidos e de outro ano recebem peso 0. Testes: Tarefa 1, `test_year_series_zeroes_invalid_steps`; Tarefa 2, `test_ltae_ignores_invalid_and_other_years`.
4. **Escolhas de B1 sem o `test`.** O limiar vem do `train` e o índice da `val`. Teste: Tarefa 4, `test_threshold_choice_uses_val_for_index`.
5. **Formato comum das predições.** As quatro famílias gravam o mesmo `pred_<split>/<id>.zarr`, que `split_metrics` e `gold_metrics` leem sem saber o modelo. Teste: Tarefa 5, `test_all_kinds_write_same_pred_format`.
6. **Proveniência da F3.** Nenhum passo da F4 regrava `eval_*.json` nem `pred_*/` das rodadas de P e B3. Testes: Tarefa 5, `test_from_eval_does_not_touch_run` e `test_gold_from_preds_writes_only_gold_file`.

---

## Estrutura de arquivos

| Arquivo | Tarefa | Responsabilidade |
|---|---|---|
| `configs/data.yaml`, `.gitignore` | 1 | `paths.pixel_samples[_mini]`; `*.npz` |
| `src/terrafm_temporal/data/pixels.py`, `scripts/05c_pixel_samples.py` | 1 | séries anuais por pixel e amostras |
| `src/terrafm_temporal/models/ltae.py`, `configs/model/p_ltae.yaml`, `models/model.py` | 2 | cabeça L-TAE |
| `src/terrafm_temporal/models/baselines.py`, `src/terrafm_temporal/train.py`, `configs/model/b2.yaml` | 3 | TempCNN e treino por pixel |
| `src/terrafm_temporal/models/baselines.py`, `configs/model/b1.yaml` | 4 | limiar clássico |
| `src/terrafm_temporal/evaluate.py`, `scripts/06_train.py`, `scripts/07_evaluate.py`, `configs/model/ref_mapbiomas.yaml` | 5 | despacho por tipo, Ref e tabela |
| `tests/test_pixels.py`, `test_ltae.py`, `test_tempcnn.py`, `test_threshold.py`, acréscimos em `test_evaluate.py` | 1–5 | testes offline |
| `tests/test_f4_real.py` | 6, 7 | aceites sobre os dados reais |

---

### Task 1: Séries anuais por pixel e amostras de B2
**Agente:** `model-engineer`.

**Arquivos:** modificar `configs/data.yaml` e `.gitignore`; criar `src/terrafm_temporal/data/pixels.py`, `scripts/05c_pixel_samples.py` e `tests/test_pixels.py`.

**Interfaces (produz):** em `terrafm_temporal.data.pixels`:
- `N_STEPS = 23`, `N_CH = 14`.
- `year_series(x: np.ndarray, valid: np.ndarray, days: np.ndarray, years: list[int]) -> np.ndarray`:
  - entrada: `x uint16[T,12,...]`, `valid bool[T,...]`, `days int32[T]`;
  - saída: `float16[Y,23,14,...]`, regra das Interpretações;
  - ano com contagem de datas ≠ 23: `ValueError`.
- `sample_pixels(forest: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]`: `forest int8[Y,S,S]` → (`rows`, `cols`), com até `n` pixels sem reposição entre os que têm algum ano ≠ −1.
- `build_samples(data_cfg: dict, split: str, aoi: str, n_per_recorte: int, seed: int, on_recorte=None) -> dict`:
  - devolve `{"x": float16[P,Y,23,14], "y": int8[P,Y], "recorte_id": str[P], "row": int16[P], "col": int16[P], "years": int16[Y]}`;
  - os ids e os rótulos vêm de `TokenDataset(data_cfg, split, aoi).ids` e `forest_of`;
  - o cubo vem de `paths.cube[_mini]`;
  - `split` ∈ {`train`, `val`}; qualquer outro dá `ValueError`.
- `scripts/05c_pixel_samples.py --config configs/data.yaml --aoi {mini,extrema}`:
  - grava `paths.pixel_samples[_mini]/train.npz` (2048 por recorte) e `val.npz` (1024 por recorte);
  - no mini, `val` = o recorte de `train`, como na F3;
  - imprime `RECORTE <id> split=<s> n=<n> s=<seg>` e `DONE split=<s> n_pixels=<n>` por split.

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_pixels.py`, sintéticos):
  ```python
  def test_year_series_shape_and_scale():          # 2 anos × 23 datas, S=4 -> [2,23,14,4,4]; DN 1000 -> 0.1
  def test_year_series_ndvi_channel():             # B08=4000, B04=1000 -> canal 12 = 0.6 (atol 1e-3)
  def test_year_series_zeroes_invalid_steps():     # passo inválido: canais 0..12 = 0 e flag 0, qualquer que seja x
  def test_year_series_groups_by_date_year():      # datas de 2019 e 2020 intercaladas -> cada janela só com o seu ano, em ordem de data
  def test_year_series_rejects_wrong_count():      # 22 datas num ano -> ValueError
  def test_sample_pixels_skips_unlabeled():        # pixels todo -1 nunca sorteados; n maior que o disponível -> todos
  def test_samples_never_open_test(tmp_path, monkeypatch):  # zarr.open_group espionado: nenhum id test aberto
  def test_main_prints_done_lines(tmp_path, monkeypatch, capsys):  # "DONE split=train" e "DONE split=val"
  ```
- [ ] **Passo 2: Rodar e ver falhar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_pixels.py -q`.
- [ ] **Passo 3: Implementar.** Leia o cubo de cada recorte uma vez e indexe só os pixels sorteados antes de montar as séries (`x[:, :, rows, cols]`), para não montar o `[Y,23,14,224,224]` na amostragem.
- [ ] **Passo 4: Rodar e ver passar:** o mesmo comando.
- [ ] **Passo 5: Mini:** `mkdir -p outputs/logs && conda run -n rnap --no-capture-output python -u scripts/05c_pixel_samples.py --aoi mini > outputs/logs/f4_pixels_mini.log 2>&1` → duas linhas `DONE`.
- [ ] **Passo 6: Commit:** `feat: add per-pixel annual series and B2 samples`.
- [ ] **Passo 7: Parada curta (amostras de Extrema).** Devolva à sessão principal o comando abaixo e **siga para a Tarefa 2** quando for retomado. As amostras só são lidas na Tarefa 6.
  `conda run -n rnap --no-capture-output python -u scripts/05c_pixel_samples.py --aoi extrema > outputs/logs/f4_pixels_extrema.log 2>&1`. Esperado: `DONE split=train n_pixels=94208` e `DONE split=val n_pixels=15360`, ou menos, se algum recorte tiver menos pixels rotulados (o log mostra o `n` de cada recorte).

### Task 2: Cabeça L-TAE (P-LTAE, ablação A2)
**Agente:** `model-engineer`.

**Arquivos:** criar `src/terrafm_temporal/models/ltae.py`, `configs/model/p_ltae.yaml` e `tests/test_ltae.py`; modificar `src/terrafm_temporal/models/model.py`.

**Interfaces:**
- Consome: a interface das cabeças da F3 (`forward(tokens, valid, doy, year_idx, n_years)`) e a codificação de data de `MambaTemporalHead`. Reaproveite a função ou o módulo de codificação de data de `temporal_mamba.py`; se estiver embutido na classe, extraia-o para uma função comum sem mudar o resultado de P (os testes de P continuam passando).
- Produz:
  - `LTAETemporalHead(d_in=768, d=128, n_head=16, d_k=8, dropout=0.2, attn_dropout=0.1, max_years=9)`, com `forward(...) -> float[B,n_years,N,d]` e `year_attention(...) -> Tensor[B·N,n_head,n_years,T]` (pesos, exposto para os testes);
  - `build_model` aceita `head: ltae`;
  - `configs/model/p_ltae.yaml`: `{name: p_ltae, head: ltae, d: 128, n_head: 16, d_k: 8, dropout: 0.2, decoder: {hidden: 64, n_layers: 3}}`.
- Cabeçalho de `ltae.py`: cita o L-TAE original (MIT, commit `d8f99bd5`) e lista as mudanças das Interpretações (máscara, entrada sem a `LayerNorm` de comprimento fixo, janela anual e codificação de data de P).

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_ltae.py`, CPU, `B=1`, `T=6`, `N=4`, `d_in=16`, `d=16`, `n_head=4`, `d_k=4`, dois anos com 3 datas cada, modo `eval`):
  ```python
  def test_ltae_output_shape():                        # [1,2,4,16]
  def test_ltae_ignores_invalid_and_other_years():     # year_attention: soma 1 por (cabeça, ano com passo válido);
                                                       # 0 nos passos inválidos e nos de outro ano;
                                                       # mudar tokens de passos inválidos -> saída igual (atol 1e-6)
  def test_ltae_empty_year_uses_parameter():           # ano sem passo válido -> saída == empty_year
  def test_ltae_values_split_across_heads():           # cabeça h só lê os canais [h*d/n_head:(h+1)*d/n_head] da entrada projetada
  def test_build_model_ltae_config():                  # p_ltae.yaml -> LTAETemporalHead
  def test_ltae_backward_runs():                       # sem NaN nos gradientes
  ```
- [ ] **Passo 2: Rodar e ver falhar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_ltae.py -q`.
- [ ] **Passo 3: Implementar.** Calcule os escores `[B·N, n_head, T]` uma vez e aplique a máscara `[B·N, Y, T]` (válido e ano = y) por broadcast, com `-inf` fora da máscara. Nos anos sem passo válido, use `empty_year` antes do softmax produzir NaN.
- [ ] **Passo 4: Rodar e ver passar:** o mesmo comando e `tests/test_temporal_heads.py`.
- [ ] **Passo 5: Commit:** `feat: add masked yearly L-TAE head for ablation A2`.

### Task 3: TempCNN e treino por pixel (B2)
**Agente:** `model-engineer`.

**Arquivos:** modificar `src/terrafm_temporal/models/baselines.py` e `src/terrafm_temporal/train.py`; criar `configs/model/b2.yaml` e `tests/test_tempcnn.py`.

**Interfaces:**
- Consome: `N_STEPS` e `N_CH` (Tarefa 1); `LOG_COLUMNS`, `make_run_dir` e `pixel_metrics`.
- Produz:
  - `TempCNN(n_ch=14, n_steps=23, hidden=64, kernel=5, fc=256, dropout=0.5)`, com `forward(x: float[M,23,14]) -> float[M]` (logits);
  - `configs/model/b2.yaml`: `{name: b2, kind: pixel, hidden: 64, kernel: 5, fc: 256, dropout: 0.5, batch_pairs: 512, predict_chunk: 65536}`;
  - `train_pixel(model_cfg: dict, data_cfg: dict, train_cfg: dict, aoi: str, epochs: int | None = None, on_epoch=None) -> Path`:
    - lê `train.npz` e `val.npz` de `paths.pixel_samples[_mini]`;
    - achata os pares (pixel, ano) com `y != -1`;
    - calcula o `pos_weight` no `train`;
    - treina com AdamW e lotes de `batch_pairs`;
    - avalia a `val` por época;
    - grava a mesma estrutura de rodada de `train()`: `train_log.csv` com `LOG_COLUMNS` e `metrics.json` com `best_epoch`, `val_*`, `pos_weight`, `n_train_pairs`, `n_val_pairs`, `epochs_run`, `epoch_s_mean` e `smoke`;
    - salva `model.pth` na melhor época;
    - aplica a paciência;
    - levanta `RuntimeError("non-finite loss at epoch <e>")` se a perda não for finita.

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_tempcnn.py`, CPU, `.npz` sintéticos em `tmp_path`):
  ```python
  def test_tempcnn_output_shape():                 # [32,23,14] -> [32]
  def test_tempcnn_layers_match_spec():            # 3 Conv1d(64, kernel 5), Linear(64*23, 256), Linear(256, 1), Dropout p=0.5
  def test_train_pixel_writes_run_files(tmp_path): # config.yaml (kind pixel, seed, git_commit), metrics.json, train_log.csv, model.pth
  def test_train_pixel_ignores_nodata_pairs(tmp_path):  # pares -1 fora da perda, do pos_weight e de n_train_pairs
  def test_train_pixel_overfits_tiny_problem(tmp_path): # rótulo = canal 12 > 0.5 na média do ano; 30 épocas -> val_bal_acc > 0.9
  def test_train_pixel_raises_on_nonfinite_loss(tmp_path, monkeypatch):
  ```
- [ ] **Passo 2: Rodar e ver falhar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_tempcnn.py -q`.
- [ ] **Passo 3: Implementar.** `train_pixel` reaproveita de `train()` o que já existe (sementes, `_pick_device`, a escrita do log e do `metrics.json`). Extraia helpers comuns se for preciso, sem mudar o comportamento de `train()`: `tests/test_train.py` continua passando.
- [ ] **Passo 4: Rodar e ver passar:** `tests/test_tempcnn.py` e `tests/test_train.py`.
- [ ] **Passo 5: Commit:** `feat: add TempCNN baseline B2 and per-pixel training`.

### Task 4: Limiar clássico (B1)
**Agente:** `model-engineer`.

**Arquivos:** modificar `src/terrafm_temporal/models/baselines.py`; criar `configs/model/b1.yaml` e `tests/test_threshold.py`.

**Interfaces (produz):**
- `INDEX_CHANNEL = {"ndvi": 12, "nbr": 13}`.
- `fit_threshold(values: np.ndarray, target: np.ndarray, grid: np.ndarray) -> tuple[float, float]`:
  - devolve (limiar, `bal_acc`) que maximiza a `bal_acc` de `values ≥ t` contra `target`, ignorando −1;
  - em empate, vale o menor limiar;
  - use histogramas por classe sobre a grade, sem um laço de `pixel_metrics` por limiar.
- `train_threshold(model_cfg: dict, data_cfg: dict, train_cfg: dict, aoi: str) -> Path`:
  - lê `data/annual[_mini]` e os rótulos de `TokenDataset(split, aoi, annual=True)` para `train` e `val`;
  - ajusta cada índice em `train` e escolhe o índice pela `bal_acc` em `val`;
  - grava `params.json` (`{"index", "channel", "threshold"}`) e `metrics.json` (`index`, `threshold`, `train_bal_acc`, `val_bal_acc`, `val_f1_forest`, `by_index` e `smoke`);
  - no mini, `val` = `train`.
- `configs/model/b1.yaml`: `{name: b1, kind: threshold, indices: [ndvi, nbr], grid: {start: -1.0, stop: 1.0, step: 0.005}}`.

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_threshold.py`):
  ```python
  def test_fit_threshold_separable():                # valores 0.2 (rótulo 0) e 0.7 (rótulo 1) -> bal_acc 1.0; limiar em (0.2, 0.7]
  def test_fit_threshold_ignores_nodata():           # pares -1 com qualquer valor não mudam o resultado
  def test_threshold_choice_uses_val_for_index(tmp_path):  # NDVI melhor no train e NBR melhor na val -> index == "nbr"
  def test_threshold_fit_never_opens_test(tmp_path, monkeypatch):
  def test_train_threshold_writes_params(tmp_path):  # params.json e metrics.json com as chaves acima
  ```
- [ ] **Passo 2: Rodar e ver falhar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_threshold.py -q`.
- [ ] **Passo 3: Implementar.**
- [ ] **Passo 4: Rodar e ver passar:** o mesmo comando.
- [ ] **Passo 5: Commit:** `feat: add classical NDVI/NBR threshold baseline B1`.

### Task 5: Despacho por tipo na predição, Ref e tabela da F4
**Agente:** `model-engineer`.

**Arquivos:** modificar `src/terrafm_temporal/evaluate.py`, `scripts/06_train.py` e `scripts/07_evaluate.py`; criar `configs/model/ref_mapbiomas.yaml`; acrescentar testes a `tests/test_evaluate.py`.

**Interfaces:**
- Consome: Tarefas 1 a 4.
- Produz:
  - `kind` de um modelo = `model_cfg.get("kind", "token")`. P, B3 e P-LTAE são `token`, e as rodadas da F3 continuam válidas sem mudança;
  - `predict_split(run_dir, data_cfg, split, aoi=None) -> Path` despacha por `kind`:
    - `token`: o código atual;
    - `pixel`: para cada recorte, monta `year_series` sobre o cubo inteiro, prediz em blocos de `predict_chunk` pares e gera `yhat[Y,S,S]`;
    - `threshold`: `feat[:, channel] >= threshold` em `data/annual[_mini]`;
    - `ref`: `forest_of(i) == 1`.

    Todos gravam o mesmo Zarr por meio de um helper comum `_write_pred(out_dir, rid, yhat, years)`, que calcula `onset` e `age`;
  - `configs/model/ref_mapbiomas.yaml`: `{name: ref_mapbiomas, kind: ref}`;
  - `scripts/06_train.py` despacha por `kind`:
    - `token` → `train`;
    - `pixel` → `train_pixel`;
    - `threshold` → `train_threshold`;
    - `ref` → cria só a pasta da rodada com `config.yaml` e um `metrics.json` (`{"kind": "ref", "n_nodata_as_0": {split: n}}`, contado em `train` e `val`), sem ler o `test`.

    As linhas impressas continuam `EPOCH ...` (quando houver épocas), `TRAIN run=<pasta> ...` e `DONE`;
  - `gold_from_preds(run_dir: Path, data_cfg: dict, split: str) -> dict | str`: calcula `gold_metrics` a partir de `run_dir/pred_<split>/` já gravado (sem predizer) e grava `run_dir/gold_<split>.json` (`{"split", "git_commit", "git_dirty", "gold"}`). Nunca escreve em `eval_*.json` nem em `pred_*/`;
  - `scripts/07_evaluate.py`:
    - `--run <pasta>` (repetível): prediz e avalia, como hoje;
    - `--from-eval <pasta>` (repetível): não prediz; lê o `eval_<split>.json` existente (erro se faltar) e só o usa na tabela;
    - `--gold`: para todas as rodadas (`--run` e `--from-eval`), roda `gold_from_preds` depois da etapa anterior;
    - a tabela passa a ter as colunas das Interpretações, na ordem dos argumentos. Para `kind: ref`, as colunas `bal_acc`, `f1_forest` e `n` mostram "—".

- [ ] **Passo 1: Escrever os testes que falham** (acréscimos em `tests/test_evaluate.py`):
  ```python
  def test_all_kinds_write_same_pred_format(tmp_path):  # token, pixel, threshold e ref sintéticos -> mesmas chaves, dtypes e formas
  def test_threshold_prediction_matches_rule(tmp_path): # feat >= t -> yhat
  def test_ref_prediction_is_label(tmp_path):           # yhat == (forest == 1); -1 -> 0
  def test_old_runs_without_kind_are_token(tmp_path):   # config.yaml da F3 (sem kind) -> caminho token
  def test_table_ref_columns(tmp_path):                 # gold dict -> números; gold "not_interpreted" -> "—"; Ref -> "—" nas colunas de pixel
  def test_from_eval_does_not_touch_run(tmp_path, monkeypatch):  # --from-eval: predict_split não é chamado; eval_*.json e pred_*/ com mtime igual
  def test_gold_from_preds_writes_only_gold_file(tmp_path):      # grava gold_<split>.json; eval_*.json e pred_*/ inalterados
  ```
- [ ] **Passo 2: Rodar e ver falhar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_evaluate.py -q`.
- [ ] **Passo 3: Implementar.**
- [ ] **Passo 4: Rodar e ver passar:** o mesmo comando, e depois a suíte offline: `conda run -n rnap --no-capture-output python -m pytest tests -q -m "not network"`. O `tests/test_f3_real.py` continua passando: a tabela da F3 não é regerada.
- [ ] **Passo 5: Commit:** `feat: dispatch prediction by model kind and add MapBiomas reference row`.

### Task 6: Fumaça no mini e parada das rodadas completas
**Agente:** `model-engineer`. Só depois que o log das amostras de Extrema terminar com as duas linhas `DONE` (a sessão principal confirma ao retomar).

**Arquivos:** criar `tests/test_f4_real.py`.

- [ ] **Passo 1: Fumaças no mini** (`--epochs 2` nas treináveis), uma por vez:
  - `scripts/06_train.py --model-config configs/model/p_ltae.yaml --aoi mini --epochs 2` → `outputs/logs/f4_train_p_ltae_mini.log`;
  - o mesmo com `b2.yaml` → `f4_train_b2_mini.log`;
  - `b1.yaml` → `f4_train_b1_mini.log`;
  - `ref_mapbiomas.yaml` → `f4_train_ref_mini.log`.

  Copie as linhas `EPOCH` (com `s=`) para o relatório.
- [ ] **Passo 2: Avaliação da fumaça:** `scripts/07_evaluate.py --run <as 4 rodadas mini> --split val --aoi mini --table f4_smoke_mini` → `outputs/logs/f4_eval_mini.log`. É só fumaça: o número não entra em tabela de resultado.
- [ ] **Passo 3: Aceites reais** (`tests/test_f4_real.py`, marcador `weights`):
  ```python
  def test_pixel_samples_complete():       # train.npz e val.npz de Extrema: formas [P,9,23,14] e [P,9]; valores finitos; só ids train/val
  def test_model_forward_real_item():      # p_ltae sobre o 1º item de train: logits [1,9,224,224] finitos
  def test_tempcnn_forward_real_pixels():  # b2 sobre 1024 pares de train.npz: logits finitos
  ```
- [ ] **Passo 4: Commit:** `test: add F4 real-data checks and mini smoke runs`.
- [ ] **Passo 5: Parada das rodadas completas.** Não rode. Devolva à sessão principal os tempos por época do mini e os comandos, todos a partir de um commit com a árvore limpa:
  ```
  conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/p_ltae.yaml --aoi extrema > outputs/logs/f4_train_p_ltae.log 2>&1
  conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/b2.yaml --aoi extrema > outputs/logs/f4_train_b2.log 2>&1
  conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/b1.yaml --aoi extrema > outputs/logs/f4_train_b1.log 2>&1
  conda run -n rnap --no-capture-output python -u scripts/06_train.py --model-config configs/model/ref_mapbiomas.yaml --aoi extrema > outputs/logs/f4_train_ref.log 2>&1
  ```
  As rodadas na GPU (P-LTAE e B2) rodam **uma depois da outra**, nunca juntas.

### Task 7: Avaliação, tabela da F4 e fechamento
**Agente:** `model-engineer`. Só depois que os quatro logs terminarem com `DONE` e a sessão principal passar as pastas das rodadas.

**Arquivos:** modificar `tests/test_f4_real.py` e `docs/PLANO_IMPLEMENTACAO.md`.

- [ ] **Passo 1: Parada de divergência:**
  - em cada `metrics.json`, `val_bal_acc` > 0,5;
  - nenhum `train_log.csv` com NaN.

  Se falhar, pare e relate.
- [ ] **Passo 2: Pontos de referência.** Confira, só lendo, se `paths.gold` (`data/gold/pontos_referencia.csv`) tem algum valor 0 ou 1 nas colunas `y2017..y2025`:
  - se tiver, use `--gold` no Passo 3;
  - se não tiver, siga sem `--gold`: as colunas `ref_*` sairão "—", e a reavaliação com os pontos (só `--gold` com `--from-eval` em todas as rodadas) fica como pendência no relatório.

  Não rode `scripts/03c_reference_blind.py` nem escreva em `data/gold/`: a junção é da sessão principal.
- [ ] **Passo 3: Avaliação:**
  ```
  conda run -n rnap --no-capture-output python -u scripts/07_evaluate.py --from-eval outputs/runs/20261202-2353_p_mamba --from-eval outputs/runs/20261203-0053_b3 --run <P-LTAE> --run <B2> --run <B1> --run <Ref> --split test --table f4_test > outputs/logs/f4_eval_test.log 2>&1
  ```
  Rode o mesmo com `--split val --table f4_val`. Se o Passo 2 tiver juntado os pontos, acrescente `--gold` aos dois comandos. Copie as linhas `EVAL` para o relatório. P e B3 entram com `--from-eval`: não são treinados nem preditos de novo, e os arquivos deles da F3 não mudam (confira que `tests/test_f3_real.py` continua passando).
- [ ] **Passo 4: Auditoria:** despache o `results-auditor` sobre as seis rodadas e as tabelas. Ele confere:
  - `config.yaml` com semente e commit, e `git_dirty: false`;
  - `metrics.json` e `eval_*.json` presentes;
  - as linhas `EVAL` dos logs iguais aos arquivos;
  - a tabela igual aos `eval_test.json`.
- [ ] **Passo 5: Aceites** (`tests/test_f4_real.py`):
  ```python
  def test_f4_runs_have_required_files():   # a rodada mais recente de *_p_ltae, *_b2, *_b1 e *_ref_mapbiomas: config.yaml, metrics.json, eval_test.json (+ model.pth em p_ltae e b2; params.json em b1)
  def test_f4_table_matches_eval_files():   # outputs/tables/f4_test.md == eval_test.json de cada rodada (4 casas)
  ```
- [ ] **Passo 6: Suíte completa:** `conda run -n rnap --no-capture-output python -m pytest tests -q -rs > outputs/logs/f4_pytest_final.log 2>&1` → 0 failed e 0 skipped. Se só os testes de rede falharem com erro HTTP do BDC, relate as linhas e não conte como falha da F4.
- [ ] **Passo 7: PLANO:** acrescente ao fim do §4.4 o item "**Decisões de 2026-12-03 (F4):**", com as Interpretações deste plano sobre B1, B2, P-LTAE, Ref e a tabela, em uma linha cada. No §4.6, registre a leitura da A2 escolhida pelo aluno em P4.
- [ ] **Passo 8: Registro de IA:** acrescente a entrada da F4 ao fim de `docs/registro_uso_ia_claude_code.md`.
- [ ] **Passo 9: Commit:** `test: add F4 acceptance checks and record baseline decisions`.
- [ ] **Passo 10: Revisão final da branch** (opus) e relatório final, com uma proposta de título e descrição do PR. A tabela do PR só traz números copiados de `outputs/tables/f4_test.md`.
