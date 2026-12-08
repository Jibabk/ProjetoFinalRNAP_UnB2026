# CLAUDE.md — TerraFM-Temporal (Projeto 2, RNAP 2026/2, UnB)

Responda sempre em **português**. O código, os identificadores e as mensagens de commit ficam em inglês. Comentários e documentação ficam em português.

## O projeto
O projeto fiscaliza a restauração de APPs no Conservador das Águas, em Extrema (MG), com séries temporais Sentinel-2. A arquitetura tem quatro partes:
1. **TerraFM-B congelado** (ICLR 2026) como encoder de cada data;
2. **cabeça temporal** com Mamba de camada única (inspirada no MambaSL) e codificação do dia real da aquisição;
3. **decodificador** a 10 m;
4. **mapa anual** de floresta 2017–2025 → ano de início e idade da regeneração → indicador por APP.

- **Fonte de verdade do escopo, das fases e do cronograma:** `docs/PLANO_IMPLEMENTACAO.md`. Leia a seção relevante antes de qualquer tarefa.
- **Roteiro entregue:** `docs/roteiro/`.

## Regras de trabalho
- **Faça só o que a tarefa pede.** Não acrescente funcionalidades, baselines, dependências, referências nem texto que não foram pedidos. Se algo parecer necessário, proponha e espere a confirmação.
- **Tarefas não triviais começam com um plano curto**, que cite a seção do plano de implementação e traga os critérios de pronto.
- **Mudanças de escopo** são registradas primeiro em `docs/PLANO_IMPLEMENTACAO.md`, com a aprovação do aluno.
- **Integridade dos resultados:**
  - nunca invente nem estime números de resultado; métricas só vêm de arquivos em `outputs/`;
  - todo experimento salva `config.yaml`, semente, hash do commit e `metrics.json` em `outputs/runs/<AAAAMMDD-HHMM>_<nome>/`.
- **Teste no mini-AOI primeiro** (1 recorte × 1 ano, `configs/aoi.yaml: mini`), e só depois rode na área toda.
- **Comandos longos** (downloads, extração de tokens, treinos) rodam em segundo plano, com log em arquivo. Acompanhe pelos logs.
- **Não versione** dados, pesos ou saídas: `data/`, `outputs/`, `*.pth`, `*.zarr` estão no `.gitignore`.
- **Caminhos** vêm sempre dos YAML em `configs/`; nada de caminho absoluto no código.

## Ambiente
- **Duas máquinas ativas (desde 04/12)**, ambas com conda env `rnap` (Python 3.11). Confira em qual você está (`nvidia-smi`) antes de rodar:
  - **GTX 1650 de 4 GB**, Windows nativo, `environment.yml` (PyTorch 2.14.1+cu126);
  - **RTX 5050 de 8 GB** (sm_120), WSL2/Ubuntu 24.04, `environment-cu130.yml` (PyTorch 2.14.1+cu130, com `TORCH_DISABLE_NATIVE_JIT=1` no próprio env, porque não há compilador C para o Triton). O repositório e `data/` ficam no disco do Linux (`~/RNAP_UnB2026`), não em `/mnt/c`. A build `cu126` não roda nesta placa.
- **Tabelas:** cada tabela declara a máquina e não mistura rodadas das duas. O `config.yaml` de cada rodada grava `torch_version`, `gpu` e `os`.
- **Dados e código entre as máquinas:** cada máquina calcula o seu `data/` com os scripts (na RTX 5050, o SICAR foi baixado de novo do CAR); os dados podem diferir entre as duas. O código circula só pelo GitHub.
- **Pontos de referência:** não rode o `03b_reference_points.py` na RTX 5050. As métricas nos pontos de referência estão liberadas desde 2026-12-07, só com a amostra de 50 pontos do PLANO §3.4; os 10 pontos de fora do sorteio ficam fora das métricas principais.
- Use fp16 na inferência e lotes pequenos.
- **Mamba:** use `mambapy` (PyTorch puro) nas duas máquinas, para manter o modelo igual ao das rodadas de F3 e F4.
- **Comandos:**
  - criar o ambiente: `conda env create -f environment.yml` (GTX 1650) ou `-f environment-cu130.yml` (RTX 5050) e depois `conda run -n rnap --no-capture-output pip install -e . --no-deps`;
  - terminal interativo: `conda activate rnap`;
  - scripts: `conda run -n rnap --no-capture-output python scripts/<NN>_<nome>.py --config configs/<arquivo>.yaml`;
  - pesos do TerraFM-B: `conda run -n rnap --no-capture-output python scripts/00_download_weights.py --config configs/model/terrafm.yaml`;
  - testes: `conda run -n rnap --no-capture-output python -m pytest tests -q`. Sem rede, acrescente `-m "not network"`; sem GPU, `-m "not gpu"`; sem os dois, um só `-m "not network and not gpu"` (com dois `-m`, o pytest usa só o último).
  - dados da F1, nesta ordem (logs em outputs/logs/, com mkdir -p antes): `python -u scripts/01_download_bdc.py --aoi mini|extrema`; `scripts/03_app_layers.py --step posses` e `--step app`; `scripts/02_labels_mapbiomas.py` (precisa do GEE autenticado; projeto por `earthengine set_project` ou `EE_PROJECT`); `scripts/03b_reference_points.py` (não sobrescreve o CSV).

## Fatos técnicos já verificados (não redescobrir)
- **BDC:**
  - STAC: `https://data.inpe.br/bdc/stac/v1/`, coleção `S2-16D-2` (composições LCF de 16 dias, 10 m, de 2017-01-01 em diante, grade `BDC_SM_V2`, projeção Albers).
  - Bandas: `B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12`, com escala 1e-4 e nodata 0. O STAC declara uint16 (`eo:bands`, DN de 0 a 10000), mas os COGs estão gravados em int16 (conferido em 25/11/2026 no item `S2-16D_V2_029030_20240625`). Converta para uint16 na leitura. `PROVENANCE` é int16 com nodata −1.
  - **Inconsistências reais do BDC** (achadas no download de Extrema, 2026-12-01; o código as trata e o plano de F1 registra as decisões):
    - **dtype misto entre tiles da mesma data:** o `SCL` de 2017-05-09 é uint8 num tile e int16 noutro. A leitura promove para o tipo inteiro comum, sem perda;
    - **COG sem CRS:** o `B03` do tile 029029 em 2017-06-10 vem sem georreferência (pixel de 1, origem em 0,0). A leitura herda o CRS e o transform de uma banda irmã do mesmo item e registra `WARN nogeo`;
    - **DN negativo pequeno:** DN entre −1000 e −1 vira 1 e o pixel continua válido (`WARN neg`, limite `bdc.neg_dn_clip_min` em `configs/data.yaml`); abaixo de −1000 a leitura falha. Na F1 houve 61 ocorrências distintas nos logs de `outputs/logs/f1_bdc_extrema*.log`, mais em B01 a B04.
  - Auxiliares: `SCL`, `CLEAROB` (0 = sem observação limpa) e `PROVENANCE` (dia do ano da aquisição escolhida).
  - **Não há Sentinel-1 no BDC.**
  - Os assets abrem sem token: um GET parcial de um COG respondeu 206 em 25/11/2026.
  - Grade BDC_SM_V2: Albers (WKT em configs/data.yaml), pixel de 10 m e tiles de 10560×10560 px, com grade de pixels contínua; o tile 029029 começa em x=5686400, y=8891200. São 23 composições por ano; a última termina em 31/12. Leia com o rasterio: o odc-stac devolve float32, porque o STAC não traz raster:bands.
- **TerraFM** (`github.com/mbzuai-oryx/TerraFM`, commit `e245c347` de 13/11/2026; pesos em `huggingface.co/MBZUAI/TerraFM`, revisão `86f62795`):
  - Licença MIT para o código e os pesos; os trechos do DINO são Apache-2.0.
  - `forward(x, is_l2a=False)` recebe **um sensor por vez** (2 canais = S1, 12 canais = S2) e devolve **só o token CLS**.
  - Todos os métodos usam `is_l2a=False` (stem **L1C**) por padrão. Para o BDC (L2A), passe sempre `is_l2a=True`.
  - Tokens de patch: `get_intermediate_layers(x, n=1, is_l2a=True, norm=True)` (196×768). Sem `norm=True`, eles saem antes da LayerNorm final.
  - Normalização oficial: `normalize(x, "s2_l2a")` sobre DN brutos (refletância×10000, o DN do BDC sem aplicar a escala). O README desaconselha o z-score por conjunto de dados.
  - Ordem das bandas (`S2_BANDS`): `B01…B08, B8A, B09, B11, B12`, a mesma do BDC.
  - O código público não tem a fusão S1/S2 por atenção cruzada.
- **MapBiomas Coleção 11** (30 m, anual): 3 = Formação Florestal (alvo); 9 = Silvicultura (**não** é floresta nativa); 15 = Pastagem; 21 = Mosaico; 12 = Formação Campestre; 11 = Campo Alagado. O download pelo site está suspenso, e o bucket público respondeu 403 em 25/11/2026. Os dados saem pelo GEE, com o projeto definido por `earthengine set_project`; a variável `EE_PROJECT`, se existir, tem precedência.
- **MambaSL** (`github.com/yoom618/MambaSL`, MIT, base TSLib) classifica a **série inteira**. Aqui, o pooling adaptativo é aplicado por janela anual.

## Registro de uso de IA (obrigatório na disciplina)
Ao fim de cada sessão de trabalho, acrescente **no final** de `docs/registro_uso_ia_claude_code.md` uma entrada neste formato. Nunca edite entradas antigas.
```
### [AAAA-MM-DD] <título curto>
- Etapa: (ambiente | dados | modelo | experimentos | análise | escrita)
- Ferramenta: Claude Code (VS Code), modelo <identificador exibido na sessão>
- Pedido do aluno: <resumo fiel>
- O que a IA fez: <arquivos criados/alterados, comandos rodados>
- Resultado: <o que funciona, onde está>
- Verificação humana: a preencher pelo aluno
- Limitações/erros: <falhas, suposições não verificadas>
```
