# F2 — Embeddings: plano de implementação

> **Para agentes:** SUB-SKILL OBRIGATÓRIA: use `superpowers:subagent-driven-development` (recomendado; neste projeto, pelo agente `orchestrator`) ou `superpowers:executing-plans` para implementar este plano tarefa a tarefa. Os passos usam caixas (`- [ ]`) para acompanhamento.

**Objetivo:** pré-calcular os tokens do TerraFM-B para os 73 recortes × 207 datas, passar na sondagem de sanidade e deixar pronta a classe `Dataset` que a F3 vai consumir. O marco C2 (§7) é "sanidade > 0,8 e dataset pronto".

**Arquitetura:**
- **Armazém de tokens (`data/tokens.py`):** um Zarr por recorte, no mesmo espírito do cubo: tokens em fp16, validade e dia do ano por token, e um `done[T]` que torna a extração retomável por data.
- **Extração (`scripts/04_extract_tokens.py`):** lê o cubo da F1, passa cada data pelo `TerraFMEncoder` da F0 (com `normalize(x, "s2_l2a")` dentro do wrapper) em fp16 e lotes pequenos, e grava no armazém. Aceita uma lista de datas, para extrair primeiro só a data da sondagem.
- **Sondagem (`probe.py`, `scripts/05_sanity_probe.py`):** regressão logística sobre os tokens de **uma** data, com o rótulo "fração de floresta do MapBiomas no patch > 0,5"; ajuste no `train`, avaliação no `val`. Grava a rodada em `outputs/runs/`.
- **Dataset (`data/dataset.py`):** um item por recorte, com tokens, máscaras, datas e o alvo de floresta por ano a 10 m; a divisão vem de `data/splits/recortes.csv`, que não é refeito.
- **Ordem:** a sondagem roda antes da extração completa. Ela precisa só de 1 data × 73 recortes, e o resultado decide se vale gastar a extração inteira. A extração completa é a última parada.

**Tecnologias:** o env `rnap`, sem dependência nova: torch 2.14.1+cu126, zarr 3, numpy, pandas e scikit-learn 1.9.1 (já no `environment.yml`).

**Spec:**
- `docs/PLANO_IMPLEMENTACAO.md`: §3.6 (volume dos tokens), §4.1 (encoder e validade do token), §4.2 (o que a F3 vai consumir), §4.7 (sondagem), §5 (estrutura), §6 (prompt da F2) e §7 (linha da F2 e C2);
- `CLAUDE.md`.

**Fatos verificados pela sessão principal em 02/12/2026** (não redescobrir):
- **Cubo de Extrema** (`data/cube/`): 73 Zarrs, `x[207,12,224,224]` uint16, `valid[207,224,224]` bool, `doy[207,224,224]` int16 (−1 sem dado), `date[207]` int32 (dias desde 1970-01-01) e `done[207]`, todo verdadeiro. As datas vão de 2017-01-01 a 2025-12-19.
- **Mini-AOI** (`data/cube_mini/r050c045.zarr`): 23 datas de 2024, todas `done`. O recorte `r050c045` também existe em `data/cube/`, com outro eixo de datas.
- **Rótulos** (`data/labels/mapbiomas_c11/<id>.zarr`): `mb_class[9,224,224]` uint8 e `year` = 2017…2025. O alvo binário sai de `mapbiomas.forest_target` (3 → 1, 0 → −1, o resto → 0).
- **Divisão** (`data/splits/recortes.csv`): colunas `recorte_id,row,col,x_min,y_max,split,block`; 46 `train`, 15 `val` e 12 `test`. O mini `r050c045` é `train`.
- **Encoder** (`encoders/terrafm_wrapper.py`): `TerraFMEncoder.from_config(load_config("configs/model/terrafm.yaml"))`; entrada `[B,12,224,224]` em DN (aceita uint16), saída `[B,196,768]`. Os pesos estão em `data/weights/TerraFM-B.pth`.
- **Fração média de pixels válidos por data de 2024**, nos 73 recortes: de 0,730 (2024-01-17) a 1,000 (2024-04-22, 2024-07-27 e 2024-08-28); 2024-07-27 tem 1,000.
- **GPU desta máquina:** GTX 1650 com 4096 MiB.

**Pré-requisitos (aluno):**
- **P1.** Revisar e aprovar este plano. A aprovação vale também para os textos novos no PLANO (Tarefas 1 e 4).
- **P2. Base da branch.** Fazer o merge do PR #1 (F1) na `main`. A branch `f2-embeddings` sai da `main` depois disso. Se o aluno preferir não esperar, a branch sai de `f1-dados`, e isso fica registrado no ledger.
- **P3. Onde roda a extração completa** (só para a Tarefa 6): nesta máquina (GTX 1650, o cubo já está aqui) ou na da RTX 2070 (exige copiar `data/cube/`, ~20 GB). A sessão principal mede o tempo por data no mini (Tarefa 5) antes de o aluno decidir.

**Desvios do §5 que a aprovação deste plano autoriza:**
- `src/terrafm_temporal/data/tokens.py`: armazém de tokens e estatísticas por patch;
- `src/terrafm_temporal/probe.py`: rótulo por patch e sondagem linear;
- `configs/probe.yaml`: parâmetros da sondagem.

**Interpretações que o aluno aprova junto com o plano:**
- **Pixel limpo do §4.1** = o `valid` do cubo da F1 (`CLEAROB>0`, SCL fora de {0,1,3,8,9,10} **e as 12 bandas > 0**). É um pouco mais estrito que o texto do §4.1, que não cita as bandas.
- **Todas as datas são extraídas**, inclusive as de tokens inválidos. A ablação A3 precisa dos passos com nuvem, e a A1 precisa da data nominal.
- **Dia do ano do token** = mediana de `doy` sobre os pixels válidos do patch com `doy ≥ 1`, arredondada com `np.rint`; −1 se não houver nenhum.
- **Rótulo da sondagem:** fração de floresta do patch = pixels com classe 3 / pixels com classe ≠ 0. O token entra na sondagem só se ≥ 50% do patch tiver rótulo (classe ≠ 0) e o token for válido. O ano do rótulo é o ano da data.
- **Data da sondagem:** 2024-07-27, fixada antes de qualquer rodada: é estação seca, tem fração válida média de 1,000 e o ano de 2024 tem rótulo. **Não se testa outra data depois de ver o resultado.**
- **A sondagem nunca lê recortes `test`.** O `StandardScaler` e o modelo são ajustados só no `train`.
- **As medianas anuais das bandas e do NDVI/NBR a 10 m (§4.2, passo 6) ficam para a F3**, junto com o decodificador que as usa.

## Restrições globais
**Ambiente e dependências**
- Rode Python com `conda run -n rnap --no-capture-output python -u ...`. O `-u` faz o log em arquivo sair linha a linha.
- Nenhuma dependência fora do `environment.yml`.
- Inferência em fp16 (`torch.autocast("cuda", dtype=torch.float16)`) e lotes pequenos (`tokens.batch_size`, 8). Os tokens são gravados em float16.

**Rede:** a F2 não precisa de rede. Nenhum teste novo leva o marcador `network`.

**Dados e caminhos**
- Os caminhos vêm só de `configs/data.yaml`, `configs/model/terrafm.yaml` e `configs/probe.yaml`. Nada de caminho absoluto no código.
- Não versione `data/`, `outputs/` nem `*.zarr`.
- **Índice do token:** o token `k` corresponde ao patch da linha `k // 14` e da coluna `k % 14`, contadas a partir do canto superior esquerdo do recorte (a ordem do `patch_embed` do ViT).
- **Validade do token:** fração de pixels `valid` no patch 16×16 ≥ `tokens.min_valid_frac` (0,5).
- **Teste:** nenhum código de treino ou de sondagem lê recortes do split `test`.

**Integridade dos resultados**
- Números de resultado vêm só de arquivos em `outputs/`.
- Toda rodada da sondagem grava `outputs/runs/<AAAAMMDD-HHMM>_sanity_probe/` com `config.yaml` (inclui `seed`, `git_commit` e `git_dirty`) e `metrics.json`.
- **Parada da sanidade:** se `bal_acc_val` < `probe.min_bal_acc` (0,8), pare e relate. A refletância ×1e-4 e o z-score por banda (§4.7) entram só como diagnóstico, e só com a aprovação do aluno.

**Idioma, commits e execução**
- Código, identificadores, mensagens de erro e commits em inglês. Comentários e documentação em português.
- Todo commit termina com a linha `Co-Authored-By:` do modelo do implementador.
- Trabalhe na branch `f2-embeddings`, sem worktree. Push e merge só com a aprovação explícita do aluno, pela sessão principal.
- Comandos longos rodam em segundo plano, com log em `outputs/logs/<nome>.log`. A pasta é criada antes, com `mkdir -p outputs/logs`.
- Os scripts terminam com `raise SystemExit(main())` e imprimem uma linha `DONE` no fim: na F1, processos que leram dados demoraram a sair depois da última linha.
- **O implementador pode rodar:** a extração do mini (23 datas), a extração da data da sondagem para os 73 recortes (73 passagens) e a sondagem. **Não pode (parada):** a extração completa de Extrema.

## Foco da revisão
1. **Ordem dos tokens × grade de patches.** Uma transposição linha/coluna degrada a sondagem e tudo que vem depois, sem erro. Teste: Tarefa 2, `test_token_index_matches_patch_grid` (pesos reais).
2. **Vazamento.** A sondagem não lê `test`, e o scaler é ajustado só no `train`. Testes: Tarefa 4, `test_collect_probe_data_never_reads_test` e `test_run_probe_fits_scaler_on_train_only`.
3. **Retomada da extração.** Datas `done` são puladas, e uma gravação interrompida nunca fica marcada `done`. Testes: Tarefa 2, `test_extract_skips_done_dates` e `test_extract_marks_done_only_after_write`.
4. **Rótulo da sondagem.** O ano do rótulo é o ano da data, e a classe 0 fica fora do denominador. Testes: Tarefa 4, `test_patch_forest_label_excludes_nodata` e `test_probe_uses_label_year_of_date`.
5. **Valores dos tokens.** Tokens finitos em fp16; patch todo nodata ainda gera token, marcado inválido. Testes: Tarefa 1, `test_token_validity_all_nodata_patch`, e Tarefa 5, `test_mini_tokens_finite`.

---

## Estrutura de arquivos

| Arquivo | Tarefa | Responsabilidade |
|---|---|---|
| `configs/data.yaml` | 1, 4 | `paths.tokens`, `paths.tokens_mini`, `paths.runs` e a seção `tokens` |
| `src/terrafm_temporal/data/tokens.py` | 1, 2 | validade e doy por patch; armazém Zarr; laço de extração |
| `scripts/04_extract_tokens.py` | 2 | CLI da extração, retomável, com log |
| `src/terrafm_temporal/data/dataset.py` | 3 | `TokenDataset` |
| `src/terrafm_temporal/utils.py` | 4 | `make_run_dir` |
| `src/terrafm_temporal/probe.py`, `configs/probe.yaml` | 4 | rótulo por patch, coleta e sondagem |
| `scripts/05_sanity_probe.py` | 4 | CLI da sondagem |
| `tests/test_tokens.py`, `tests/test_extract_tokens.py`, `tests/test_dataset.py`, `tests/test_probe.py` | 1–4 | testes offline |
| `tests/test_f2_real.py` | 5, 6 | aceites sobre os dados reais |

---

### Task 1: Configuração, estatísticas por patch e armazém de tokens
**Agente:** `model-engineer`.

**Arquivos:** modificar `configs/data.yaml` e `docs/PLANO_IMPLEMENTACAO.md`; criar `src/terrafm_temporal/data/tokens.py` e `tests/test_tokens.py`.

**Interfaces (produz):**
- `configs/data.yaml`:
  - `paths.tokens: data/tokens` e `paths.tokens_mini: data/tokens_mini` (separados pelo mesmo motivo de `cube_mini`);
  - `tokens: {patch_px: 16, min_valid_frac: 0.5, batch_size: 8, device: cuda}`.
- Em `terrafm_temporal.data.tokens`:
  - `token_validity(valid: np.ndarray, patch_px: int, min_frac: float) -> np.ndarray`: `valid[T,S,S]` bool → `bool[T,(S/p)²]`;
  - `token_doy(doy: np.ndarray, valid: np.ndarray, patch_px: int) -> np.ndarray`: → `int16[T,(S/p)²]`, regra das Interpretações;
  - `create_token_store(path: Path, days: np.ndarray, n_tokens: int, dim: int) -> zarr.Group`: arrays `tokens[T,N,D]` float16 (chunk de uma data), `token_valid[T,N]` bool, `token_doy[T,N]` int16 (preenchido com −1), `date[T]` int32 e `done[T]` bool. Reabre um armazém existente se o eixo de datas e a forma coincidem; senão levanta `ValueError`. Mesma lógica de criação interrompida de `bdc.create_cube`;
  - `write_token_date(store: zarr.Group, t: int, tokens: np.ndarray, valid: np.ndarray, doy: np.ndarray) -> None`: `done[t]` só vira `True` depois dos três arrays.
- `S % patch_px != 0` levanta `ValueError`.

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_tokens.py`, sintéticos com `S=32`, `patch_px=16`):
  ```python
  def test_token_validity_threshold():          # patch com exatamente 50% válido -> True; 49,6% -> False
  def test_token_validity_index_order():         # só o patch (linha 0, coluna 1) inválido -> token 1 False, os outros True
  def test_token_validity_all_nodata_patch():    # valid todo False -> todos os tokens False, forma [T,4]
  def test_token_doy_median_of_valid_pixels():   # doy 100 nos válidos e 300 nos inválidos -> 100
  def test_token_doy_rounds_and_flags_empty():   # mediana 100,5 -> 100 (np.rint, par); patch sem válido -> -1
  def test_token_store_create_reopen_and_mismatch(tmp_path):  # reabre igual; outro eixo de datas -> ValueError
  def test_write_token_date_sets_done_last(tmp_path):         # falha simulada no 2º array -> done[t] continua False
  ```
- [ ] **Passo 2: Rodar e ver falhar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_tokens.py -q` → falha de import.
- [ ] **Passo 3: Implementar** as funções acima. As estatísticas por patch usam `reshape(T, S/p, p, S/p, p)` e reduzem nos eixos 2 e 4, nessa ordem, para que o token `k` seja o patch `(k // n, k % n)`. A mediana usa `np.nanmedian` sobre os pixels selecionados.
- [ ] **Passo 4: Rodar e ver passar:** o mesmo comando → todos passam.
- [ ] **Passo 5: PLANO §4.1:** acrescente ao fim do item "Validade do token": " Decisão de 2026-12-02: pixel limpo = o `valid` do cubo da F1 (inclui as 12 bandas > 0). Os tokens de todas as datas são gravados, com `token_valid` e `token_doy` (mediana de `doy` nos pixels válidos do patch), em `data/tokens/<recorte_id>.zarr`."
- [ ] **Passo 6: Commit:** `feat: add token store and per-patch validity and doy`.

### Task 2: Extração retomável dos tokens
**Agente:** `model-engineer`.

**Arquivos:** modificar `src/terrafm_temporal/data/tokens.py`; criar `scripts/04_extract_tokens.py` e `tests/test_extract_tokens.py`.

**Interfaces:**
- Consome: Task 1; `bdc.create_cube`/o layout do cubo; `TerraFMEncoder`.
- Produz, em `terrafm_temporal.data.tokens`:
  - `extract_recorte(cube: zarr.Group, store: zarr.Group, encoder: torch.nn.Module, t_indices: list[int], batch_size: int, device: str, patch_px: int, min_valid_frac: float) -> int`: processa, em lotes, os `t_indices` que ainda não estão `done` no armazém e devolve quantas datas gravou. Em `device="cuda"`, roda sob `torch.autocast("cuda", dtype=torch.float16)`; grava `tokens` como float16. Datas não `done` no cubo levantam `RuntimeError`.
- `scripts/04_extract_tokens.py`:
  - argumentos: `--config` (padrão `configs/data.yaml`), `--model-config` (padrão `configs/model/terrafm.yaml`), `--aoi {mini,extrema}` (obrigatório), `--dates AAAA-MM-DD ...` (opcional; sem ele, todas as datas), `--device` (padrão `tokens.device`);
  - lê os cubos de `paths.cube_mini` ou `paths.cube`, em ordem de nome, e grava em `paths.tokens_mini` ou `paths.tokens`, com o mesmo nome de arquivo;
  - uma data de `--dates` que não está no eixo levanta `ValueError` antes de qualquer gravação;
  - imprime `RECORTE <id> written=<n> s=<seg>` ou `SKIP <id>` e, no fim, `DONE n_recortes=<n> n_dates=<m>`, onde `m` é o número de datas pedidas.

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_extract_tokens.py`, com um encoder falso que devolve `[B,N,D]` determinístico a partir da entrada, e cubos sintéticos criados com `bdc.create_cube`):
  ```python
  def test_extract_writes_requested_dates_only(tmp_path):     # t_indices=[1] -> done == [F,T,F]
  def test_extract_skips_done_dates(tmp_path):                # 2ª chamada devolve 0 e não chama o encoder
  def test_extract_marks_done_only_after_write(tmp_path):     # encoder que falha no 2º lote -> só o 1º lote done
  def test_extract_rejects_cube_date_not_done(tmp_path):      # RuntimeError
  def test_main_unknown_date_fails_before_writing(tmp_path, monkeypatch):  # ValueError; nenhum armazém criado
  def test_main_prints_done_line(tmp_path, monkeypatch, capsys):          # "DONE n_recortes=2 n_dates=3"
  ```
  E um teste com os pesos reais (`@pytest.mark.weights`, CPU):
  ```python
  def test_token_index_matches_patch_grid(real_encoder):
      # entrada = um recorte do mini; troca só o patch (linha 2, coluna 9) por DN 3000 em todas as bandas;
      # o token com maior variação (norma da diferença) é 2*14 + 9
  ```
- [ ] **Passo 2: Rodar e ver falhar.**
- [ ] **Passo 3: Implementar** `extract_recorte` e o script. O encoder é criado uma vez, movido para o `device`; os cubos são abertos só para leitura.
- [ ] **Passo 4: Rodar e ver passar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_extract_tokens.py -q`.
- [ ] **Passo 5: Commit:** `feat: add resumable TerraFM token extraction script`.

### Task 3: Dataset de tokens
**Agente:** `model-engineer`.

**Arquivos:** criar `src/terrafm_temporal/data/dataset.py` e `tests/test_dataset.py`.

**Interfaces:**
- Consome: o armazém da Task 1; `mapbiomas.forest_target`; `paths.splits`, `paths.tokens`, `paths.labels`.
- Produz `TokenDataset(torch.utils.data.Dataset)`:
  - `__init__(self, data_cfg: dict, split: str)`: `split` ∈ {`train`, `val`, `test`}, senão `ValueError`. Os ids vêm de `paths.splits`, em ordem de `recorte_id`. Se o armazém de algum id não existir ou não estiver todo `done`, levanta `RuntimeError` com o id;
  - `__len__` = número de recortes do split;
  - `__getitem__(i) -> dict` com: `recorte_id: str`, `tokens: float16[T,196,768]`, `token_valid: bool[T,196]`, `token_doy: int16[T,196]`, `date: int32[T]`, `forest: int8[Y,224,224]` (de `forest_target`) e `years: int16[Y]`, todos tensores torch. Os Zarr são abertos no `__getitem__`, para funcionar com `num_workers > 0`.

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_dataset.py`, com armazéns, rótulos e um CSV de divisão sintéticos em `tmp_path`, e um `data_cfg` com os caminhos apontando para lá):
  ```python
  def test_dataset_lists_only_its_split(tmp_path):        # 3 ids train, 1 val -> len 3 e 1; nenhum id de val em train
  def test_dataset_item_shapes_and_dtypes(tmp_path):
  def test_dataset_forest_target_from_labels(tmp_path):    # classe 3 -> 1, 9 -> 0, 0 -> -1
  def test_dataset_rejects_incomplete_store(tmp_path):     # um done False -> RuntimeError com o id
  def test_dataset_rejects_unknown_split(tmp_path):
  ```
- [ ] **Passo 2: Rodar e ver falhar.**
- [ ] **Passo 3: Implementar** `TokenDataset`.
- [ ] **Passo 4: Rodar e ver passar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_dataset.py -q`.
- [ ] **Passo 5: Commit:** `feat: add token dataset for temporal head training`.

### Task 4: Sondagem de sanidade
**Agente:** `model-engineer`.

**Arquivos:** modificar `src/terrafm_temporal/utils.py` e `docs/PLANO_IMPLEMENTACAO.md`; criar `configs/probe.yaml`, `src/terrafm_temporal/probe.py`, `scripts/05_sanity_probe.py` e `tests/test_probe.py`.

**Interfaces:**
- `configs/probe.yaml`: `{date: "2024-07-27", forest_threshold: 0.5, min_labeled_frac: 0.5, seed: 2026, max_iter: 1000, min_bal_acc: 0.8, run_name: sanity_probe}`.
- `configs/data.yaml`: `paths.runs: outputs/runs`.
- Em `terrafm_temporal.utils`: `make_run_dir(runs_dir: Path, name: str, config: dict, seed: int) -> Path` cria `<runs_dir>/<AAAAMMDD-HHMM>_<name>/` e grava `config.yaml` = `config` mais `seed`, `git_commit` (`git rev-parse HEAD`) e `git_dirty` (bool, de `git status --porcelain`). Uma pasta que já existe levanta `FileExistsError`.
- Em `terrafm_temporal.probe`:
  - `patch_forest_label(mb_class: np.ndarray, patch_px: int, threshold: float, min_labeled_frac: float) -> tuple[np.ndarray, np.ndarray]`: `mb_class[S,S]` uint8 → `(label bool[N], usable bool[N])`, regra das Interpretações (fração > `threshold`);
  - `collect_probe_data(data_cfg: dict, probe_cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]`: `split` ∈ {`train`, `val`}, senão `ValueError` (inclusive `test`). Lê, de cada recorte do split, os tokens da data `probe_cfg["date"]` (que precisa estar `done`) e o rótulo do ano dessa data; devolve `X float32[M,768]` e `y bool[M]` dos tokens válidos e utilizáveis;
  - `run_probe(X_tr, y_tr, X_val, y_val, seed: int, max_iter: int) -> dict`: `StandardScaler` + `LogisticRegression(class_weight="balanced")`, ajustados só no treino; devolve `{"bal_acc_train", "bal_acc_val", "n_train", "n_val", "pos_frac_train", "pos_frac_val"}` (`sklearn.metrics.balanced_accuracy_score`).
- `scripts/05_sanity_probe.py`: `--config configs/data.yaml --probe-config configs/probe.yaml`; cria o run dir, grava `metrics.json` (as métricas mais `date`, `label_year`, `passed = bal_acc_val >= min_bal_acc`), imprime `PROBE date=<d> n_train=<n> n_val=<n> bal_acc_val=<v> passed=<b> run=<pasta>` e `DONE`.

- [ ] **Passo 1: Escrever os testes que falham** (`tests/test_probe.py`, sintéticos):
  ```python
  def test_patch_forest_label_threshold():             # 60% floresta -> True; 50% -> False
  def test_patch_forest_label_excludes_nodata():       # 30% classe 3, 40% classe 0, 30% classe 15 -> fração 0,5 -> False; usable True
  def test_patch_forest_label_unusable_when_mostly_nodata():  # 60% classe 0 -> usable False
  def test_probe_uses_label_year_of_date(tmp_path):    # rótulos diferentes em 2023 e 2024; date 2024-07-27 -> y do ano 2024
  def test_collect_probe_data_never_reads_test(tmp_path):     # split="test" -> ValueError; ids test nunca abertos
  def test_collect_probe_data_drops_invalid_tokens(tmp_path):
  def test_run_probe_fits_scaler_on_train_only():      # val com deslocamento grande na média não altera o scaler ajustado
  def test_run_probe_separable_data():                 # classes separáveis -> bal_acc_val > 0,95
  def test_make_run_dir_writes_seed_and_commit(tmp_path, monkeypatch):  # config.yaml com seed, git_commit (40 hex), git_dirty
  ```
- [ ] **Passo 2: Rodar e ver falhar.**
- [ ] **Passo 3: Implementar** o que está nas Interfaces. O script passa `repo_path(data_cfg["paths"]["runs"])` ao `make_run_dir`.
- [ ] **Passo 4: Rodar e ver passar:** `conda run -n rnap --no-capture-output python -m pytest tests/test_probe.py -q`.
- [ ] **Passo 5: PLANO §4.7:** acrescente ao fim do item "Teste": " Decisão de 2026-12-02: a data é 2024-07-27 (estação seca, fração válida média 1,000), fixada antes de qualquer rodada; ajuste no `train` e avaliação no `val`, sem ler o `test`; rótulo = classe 3 sobre os pixels com classe ≠ 0, com ≥ 50% do patch rotulado."
- [ ] **Passo 6: Commit:** `feat: add linear sanity probe on single-date tokens`.

### Task 5: Mini, extração da data da sondagem e C2
**Agente:** `model-engineer`.

**Arquivos:** criar `tests/test_f2_real.py`.

- [ ] **Passo 1: Mini.** `mkdir -p outputs/logs && conda run -n rnap --no-capture-output python -u scripts/04_extract_tokens.py --aoi mini > outputs/logs/f2_tokens_mini.log 2>&1`. Esperado: `DONE n_recortes=1 n_dates=23`. Copie para o relatório as linhas `RECORTE` com o tempo, que a sessão principal usa para o P3.
- [ ] **Passo 2: Testes do mini** (`tests/test_f2_real.py`, marcador `weights`):
  ```python
  def test_mini_tokens_finite():         # data/tokens_mini/r050c045.zarr: done todo True; tokens finitos; std > 0
  def test_mini_tokens_match_encoder():  # data 0: tokens do armazém x encoder fp32 em CPU sobre o cubo -> similaridade de cosseno média >= 0,99 (o critério do test_fp16_autocast_matches_fp32 da F0)
  ```
- [ ] **Passo 3: Data da sondagem para Extrema.** `conda run -n rnap --no-capture-output python -u scripts/04_extract_tokens.py --aoi extrema --dates 2024-07-27 > outputs/logs/f2_tokens_probe_date.log 2>&1`. Esperado: `DONE n_recortes=73 n_dates=1`.
- [ ] **Passo 4: Sondagem.** `conda run -n rnap --no-capture-output python -u scripts/05_sanity_probe.py > outputs/logs/f2_sanity_probe.log 2>&1`. Copie a linha `PROBE` para o relatório. **Se `passed=False`, pare** (parada da sanidade) e devolva a pasta da rodada e o `metrics.json`.
- [ ] **Passo 5: Auditoria.** Despache o `results-auditor` sobre a pasta da rodada: `config.yaml` com semente e commit, `metrics.json` presente e a linha `PROBE` do log igual ao arquivo.
- [ ] **Passo 6: Commit:** `test: add F2 real-data checks for mini tokens`.
- [ ] **Passo 7: Parada da extração completa.** Não rode. Devolva à sessão principal o comando abaixo, os tempos do Passo 1 e o resultado da sondagem:
  `conda run -n rnap --no-capture-output python -u scripts/04_extract_tokens.py --aoi extrema > outputs/logs/f2_tokens_extrema.log 2>&1`

### Task 6: Fechamento
**Agente:** `model-engineer`. Só depois que o log da extração completa terminar com `DONE n_recortes=73 n_dates=207`.

**Arquivos:** modificar `tests/test_f2_real.py` e `docs/PLANO_IMPLEMENTACAO.md`.

- [ ] **Passo 1: Aceites dos dados reais** (`tests/test_f2_real.py`):
  ```python
  def test_all_token_stores_complete():   # 73 armazéns em paths.tokens, ids = os de recortes.csv, done todo True, date = date do cubo
  def test_dataset_loads_every_split():   # TokenDataset train/val/test: len 46/15/12; 1º item de cada com formas da Task 3 e tokens finitos
  def test_probe_run_passed():            # metrics.json da rodada mais recente de *_sanity_probe: passed True e bal_acc_val >= min_bal_acc
  ```
- [ ] **Passo 2: Suíte completa:** `conda run -n rnap --no-capture-output python -m pytest tests -q -rs` → 0 failed e 0 skipped.
- [ ] **Passo 3: PLANO §3.6:** troque, no item "Tokens do TerraFM", o "≈ **3–5 GB**" pelo tamanho medido de `data/tokens/` (do `du`), com a data da medição.
- [ ] **Passo 4: Registro de IA:** acrescente a entrada da F2 ao fim de `docs/registro_uso_ia_claude_code.md`.
- [ ] **Passo 5: Commit:** `test: add F2 acceptance checks on full token extraction`.
- [ ] **Passo 6: Revisão final da branch** (opus) e relatório final, com uma proposta de título e descrição do PR.
