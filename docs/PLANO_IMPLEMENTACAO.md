# Plano de implementação — TerraFM-Temporal (Projeto 2, RNAP 2026/2)

- **Versão:** 24/11/2026
- **Prazo-alvo:** 14/12/2026, com 15/12 de folga. Ajuste as datas se o prazo oficial for outro.
- **Ferramenta de desenvolvimento:** Claude Code no VS Code.
- **Escopo:** este documento é a referência de escopo, fases e critérios de pronto. Mudanças de escopo devem ser registradas aqui antes de virar código.

---

## 0. Decisões já tomadas e consequências

| Decisão | Consequência para o projeto |
|---|---|
| Prazo de ~3 semanas | Desenvolver primeiro um MVP. As extensões só entram se os marcos forem cumpridos. |
| MVP incremental | Primeiro: S2 em composições, treino em Extrema e mapa anual. Depois, em ordem de prioridade: datas reais de aquisição, saída por trajetória, Sentinel-1 e séries por aquisição. |
| Imagens do Brazil Data Cube (BDC), cubo `S2-16D-2` | O BDC **não tem Sentinel-1**: nenhuma coleção S1 foi encontrada. O MVP usa só o Sentinel-2. A hipótese H2 (S1+S2) vira extensão, com o S1 RTC do Planetary Computer, ou trabalho futuro. |
| Treino em Extrema e teste nas Posses | A sub-bacia das Posses tem só ~1.200 ha, o que dá 2–3 recortes de 224×224. Ela fica reservada para teste e fiscalização. O treino usa o resto do município. |
| Normalização oficial do TerraFM (25/11) | O commit `e245c347` do upstream publicou `normalize(x, "s2_l2a")`, a ordem das bandas e a licença MIT. O wrapper recebe DN brutos e usa essa normalização; a sondagem da seção 4.7 só a confirma. |
| Desenvolvimento nesta máquina, execução em outra (25/11) | Os testes rodam na GTX 1650 de 4 GB; as rodadas completas, em outra máquina, com RTX 2070 Max-Q de 8 GB. O `environment.yml` serve às duas, que são Turing (sm_75). |
| Segunda máquina ativa: RTX 5050 em WSL2 (04/12) | Entra uma máquina com RTX 5050 de 8 GB (Blackwell, sm_120), dentro do WSL2 (Ubuntu 24.04), e as duas ficam ativas para desenvolvimento e rodadas: a GTX 1650 em Windows com `environment.yml` (`torch 2.14.1+cu126`) e a RTX 5050 com `environment-cu130.yml` (`torch 2.14.1+cu130`); o env se chama `rnap` nas duas. A build `cu126` não tem kernels para sm_120. O Windows nativo foi descartado na RTX 5050 porque o Smart App Control bloqueia os binários do conda-forge. No Linux o PyTorch despacha algumas operações para kernels Triton, que exigem um compilador C; o env da RTX 5050 define `TORCH_DISABLE_NATIVE_JIT=1` e usa os kernels CUDA nativos do PyTorch. **Regras:** (1) cada tabela declara a máquina e não mistura rodadas das duas, porque as builds podem dar números diferentes com a mesma semente; (2) o `config.yaml` de cada rodada grava `torch_version`, `gpu` e `os`; (3) cada máquina calcula o seu `data/` com os próprios scripts (BDC, MapBiomas pelo GEE, APP, recortes, tokens, séries anuais, amostras por pixel); na RTX 5050 o pacote do SICAR é baixado de novo do CAR e pode ser mais novo que o da F1, e o BDC e o MapBiomas também são baixados de novo, então os dados das duas máquinas podem diferir, o que reforça a regra (1); (4) os pontos de referência (`data/gold/pontos_referencia.csv`) ainda não foram interpretados: o `03b_reference_points.py` não roda na RTX 5050 e as métricas nos pontos de referência não são usadas até nova decisão; (5) o código circula só pelo GitHub. |

> **Impacto no artigo final.** O roteiro fala em S1+S2 e só nas Posses. O artigo terá de dizer que o MVP usa apenas S2 (BDC) e treina em Extrema. Se o S1 entrar como extensão, isso também precisa constar.

---

## 1. Objetivo do MVP e critérios de pronto

**Pipeline completo:** cubo S2 do BDC → TerraFM-B congelado → cabeça temporal → mapa anual floresta/não floresta a 10 m (2017–2025) → ano de início e idade da regeneração → indicador de conformidade por APP nas Posses.

**Pronto quando:**
1. `scripts/` reproduz de ponta a ponta, a partir de arquivos de configuração, o download, os rótulos, os embeddings, o treino, a avaliação e o relatório por APP.
2. Existe uma tabela de resultados no conjunto de teste (Posses, rótulos de referência) com:
   - **P**, o modelo proposto;
   - **B3**, o TerraFM data a data;
   - **B2**, uma rede temporal treinada do zero;
   - **B1**, o método clássico;
   - **MapBiomas**, como referência.
3. Pelo menos duas ablações rodadas (A1 e A2, seção 4.6).
4. Há figuras para o artigo: mapas, ano de início, indicador por APP e exemplos de trajetórias.
5. O repositório GitHub `Jibabk/ProjetoFinalRNAP_UnB2026` (antes `Jibabk/RNAP_UnB2026`) está publicado, com README de reprodução.

---

## 2. Ambiente

**Recomendação:** Windows nativo com Miniforge (conda-forge), VS Code e a extensão do Claude Code. É o caminho com menos peças para 3 semanas.

**Desde 04/12:** além da GTX 1650 (tabela abaixo), uma RTX 5050 em WSL2, com `environment-cu130.yml` (`torch 2.14.1+cu130`, `TORCH_DISABLE_NATIVE_JIT=1`); ver a decisão de 04/12 na seção 0.

| Item | Escolha | Observação |
|---|---|---|
| Python | 3.11, num ambiente conda chamado `rnap` | Instalar GDAL e rasterio pelo conda-forge, não pelo pip. |
| PyTorch | 2.14.1 com CUDA 12.6 (wheel `cu126`, pelo pip) | Desenvolvimento e testes na GTX 1650 de 4 GB; rodadas completas em outra máquina, com RTX 2070 Max-Q de 8 GB. Inferência do TerraFM em fp16. |
| Mamba | `mambapy` 1.2.0 (PyTorch puro) | O `mamba-ssm` usado pelo MambaSL só roda em Linux com NVIDIA. Usar WSL2 só se o `mambapy` for lento demais. Com sequências de ~200 passos e d=128, o `mambapy` deve bastar. |
| Dados geoespaciais | `pystac-client`, `odc-stac` (ou `stackstac`), `rasterio`, `rioxarray`, `xarray`, `zarr`, `geopandas`, `shapely`, `pyproj` | |
| Treino e avaliação | `numpy`, `pandas`, `scikit-learn`, `ruptures`, `tqdm`, `pyyaml`, `matplotlib`, `tensorboard` | |
| Opcional | `earthengine-api` (MapBiomas pelo GEE) e `planetary-computer` (S1 RTC, extensão) | |

**Armazenamento:** prever ~30 GB livres fora do git, por exemplo em `D:\UNB\TCC\dados_rnap\`. Estimativa na seção 3.6.

---

## 3. Dados

### 3.1 Área de estudo e partições
- **Área total:** município de Extrema (MG). A grade de recortes de 224×224 px, ou 2,24 km, é alinhada à grade do BDC (Albers, `BDC_SM_V2`, 10 m).
- **Teste:** a sub-bacia das Posses, mais um buffer de 500 m. Nenhum pixel do teste entra no treino.
- **Validação:** blocos espaciais, ~20% dos recortes de treino, sorteados por bloco e não por pixel.
- **Transferência (extensão):** Joanópolis e Nazaré Paulista (SP).

### 3.2 Imagens: BDC `S2-16D-2`
- **Produto:** "Sentinel-2/MSI – Level-2A – Data Cube – LCF 16 days". As composições são de 16 dias, com o pixel de menor cobertura de nuvem (*Least Cloud Cover First*). Período: de 2017-01-01 até hoje. Pixel de 10 m.
- **Bandas (12):** `B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12`, gravadas em int16 (o STAC declara uint16), com DN de 0 a 10000, escala 0,0001 e nodata 0. Decisão de 2026-12-01 (aprovada pelo aluno): DN negativo entre −1000 e −1 (refletância entre −0,1 e 0) vira 1 na leitura e o pixel continua válido; abaixo de −1000 a leitura falha. Cada ocorrência gera `WARN neg` no log (achado em 2017-09-30, min=−5). São exatamente os 12 canais que o ramo S2 do TerraFM espera.
- **Auxiliares:**
  - `SCL`, a classificação de cena;
  - `CLEAROB`, o número de observações limpas (0 = sem observação válida);
  - `TOTALOB`;
  - `PROVENANCE`, o **dia do ano da aquisição** escolhida para cada pixel;
  - `NDVI`, `EVI` e `NBR`, em int16 com escala 0,0001.
- **Série:** 2017–2025, ~23 composições por ano, ~207 passos.
- **Acesso:** STAC em `https://data.inpe.br/bdc/stac/v1/`, coleção `S2-16D-2`. Os assets são COGs. Os assets abrem sem token (§9.1).
- **Formato local:** um Zarr por recorte, em data/cube/<recorte_id>.zarr, com x[T,12,224,224] (uint16, DN convertido do int16 dos COGs), valid[T,224,224] (bool), doy[T,224,224] (int16, −1 = sem aquisição), date[T] (int32, dias desde 1970-01-01, início da composição) e done[T] (bool, para retomar o download). São 23 composições por ano; a última termina em 31/12, então nenhuma atravessa o ano (conferido em 25/11/2026).

### 3.3 Rótulos fracos: MapBiomas Coleção 11 (30 m, anual)
- **Classes relevantes:** 3 = Formação Florestal (alvo), 9 = Silvicultura (**não** é floresta nativa; o eucalipto é comum na região), 15 = Pastagem, 21 = Mosaico de usos, 12 = Formação Campestre e 11 = Campo Alagado.
- **Alvo binário:** floresta = classe 3; não floresta = o resto. Pixels de nodata são mascarados.
- **Acesso:** o download direto pelo site está **suspenso**, e o MapBiomas indica os assets no Google Earth Engine.
  - Opção 1: conta GEE gratuita e exportação do recorte de Extrema para 2017–2025.
  - Opção 2: o toolkit de recorte do MapBiomas.
  - Plano B: uma coleção anterior no bucket público, se ainda estiver acessível.
- **Alinhamento:** reprojetar para a grade do BDC a 10 m por vizinho mais próximo. Registrar a perda de resolução, porque o rótulo é de 30 m.
- A Coleção 11 cobre 1985–2025 (§9.2). O bucket público do MapBiomas respondeu 403 em 25/11/2026, então o acesso é pela opção 1 (GEE). Os rótulos alinhados ficam em data/labels/mapbiomas_c11/<recorte_id>.zarr, com mb_class[Y,224,224] (uint8, classe original, 0 = nodata) e year[Y].

### 3.4 Rótulos de referência (ouro), para teste
- **Quantidade:** ~200 pontos estratificados pela trajetória no MapBiomas, sobretudo nas Posses:

| Estrato | Pontos |
|---|---|
| Floresta estável | 40 |
| Não floresta estável | 40 |
| Ganho de floresta entre 2018 e 2024 | 60 (sobreamostrado, é raro) |
| Perda | 20 |
| Silvicultura | 20 |
| Aleatórios dentro de APP | 20 |

  Se houver poucos pontos de ganho nas Posses, completar com blocos de teste de Extrema.
- **Interpretação:** ano a ano (2017–2025), com o histórico do Google Earth Pro e as composições RGB do próprio cubo.
- **Arquivo:** `data/gold/pontos_referencia.csv`, com as colunas `id, lon, lat, estrato, y2017..y2025 (1/0/-1 incerto), fonte, obs`.
- **Tempo:** ~6–8 h, divididas entre 26/11 e 04/12. Esta é a tarefa manual mais longa; comece cedo.
- **Atualização de 2026-12-07 (aprovada pelo aluno): amostra de 50 pontos.**
  - **Redução:** a interpretação passa de 200 para 50 pontos cegos, por causa do tempo. O sorteio é estratificado pelo estrato do 03b, com semente 20261207 e alocação pelos maiores restos: app_aleatorio 5, floresta_estavel 10, ganho 15, nao_floresta_estavel 10, perda 5, silvicultura 5. Script: `outputs/gold_interpretacao/sortear_50.py`, que lê só `id_cego` e `estrato`; lista em `amostra_50.txt`.
  - **Fonte:** o histórico do Google Earth Web, interpretado pela IA (Claude in Chrome) com uma imagem por ano, de 2017 até a imagem base. Os critérios, a regra de borda e a interpolação estão em `outputs/gold_interpretacao/google_earth/CRITERIOS.md`, e os rótulos em `outputs/gold_interpretacao/rotulos_ge.csv`. O aluno revisou e aprovou os rótulos em 2026-12-07, antes da junção e das métricas.
  - **Cobertura:** foram rotulados 37 dos 50 pontos. Ficaram sem rótulo B057, B087, B115, B167, B172, B175, B177, B180, B186, B190, B191, B192 e B194. Dos 37, 35 caem em recortes de `test` e 2 em `val`.
  - **Pontos fora do sorteio:** B003, B007, B014, B044, B095, B096, B101, B102, B123 e B171 foram rotulados antes do sorteio. Ficam registrados à parte e fora das métricas principais.
  - **Métricas:** as métricas nos pontos de referência ficam liberadas. Valem sobre os pontos sorteados e rotulados, com o n declarado.
  - **Junção:** `montar_cego_ge.py` grava o CSV cego `pontos_referencia_cego_ge.csv` e a lista `amostra_rotulada.txt` (37 ids). Depois da revisão do aluno, `03c --step merge --sample --config configs/data_gold50.yaml` grava `data/gold1/pontos_referencia_50.csv` (`paths.gold_eval`) sem tocar em `pontos_referencia.csv`. O `07_evaluate --gold` e o `07b` leem `paths.gold_eval` quando ele existe.
- **Atualização de 2026-12-09 (aprovada pelo aluno, depois da entrega): amostra ampliada para a apresentação.** O artigo e o relatório entregues não mudam; a tabela de 50 pontos (`f6_final_gold50_test`) e os arquivos dela ficam como estão.
  - **Objetivo:** estreitar a incerteza das métricas nos pontos. Mais pontos não melhoram o modelo; as métricas são calculadas uma vez e relatadas como saírem, e os rótulos não mudam depois de vistas as métricas. A regra de superioridade continua valendo.
  - **Sorteio extra:** +50 pontos entre os 150 cegos fora de `amostra_50.txt`, estratificado com a mesma alocação (app_aleatorio 5, floresta_estavel 10, ganho 15, nao_floresta_estavel 10, perda 5, silvicultura 5, proporcional aos 150 restantes), semente 20261209. Os ids sorteados são embaralhados com a mesma semente numa ordem fixa de interpretação. Script: `outputs/gold_interpretacao/sortear_ext.py`, que lê só `id_cego` e `estrato` e imprime só contagens; lista em `amostra_ext.txt`, na ordem fixa. A união com os 50 é uma amostra proporcional de 100.
  - **Pontos rotulados antes do sorteio:** dos 10, entram só os sorteados, com o rótulo cego do Google Earth que já têm em `rotulos_ge.csv`. Os não sorteados continuam fora.
  - **Interpretação:** mesmo método e mesmos critérios (`CRITERIOS.md`), em sessões com o Claude in Chrome, gravando em arquivos novos (`rotulos_ge_ext_*.csv`); o aluno revisa os rótulos antes da junção.
  - **Ordem e corte:** primeiro os 13 sorteados sem rótulo da amostra de 50; depois os novos, na ordem fixa. Corte em 2026-12-10 às 16h: entram nas métricas os pontos sorteados e rotulados até o corte, com o n declarado.
  - **Arquivos novos (nada é sobrescrito):** `configs/data_gold_ext.yaml` (`gold_sample` = `amostra_ext_rotulada.txt`, `gold_sample_blind` = `pontos_referencia_cego_ge_ext.csv`, `gold_eval` = `data/gold1/pontos_referencia_ext.csv`), `montar_cego_ge_ext.py`; o `07_evaluate` e o `07c` ganham `--gold-tag ext`, que grava e lê `gold_ext_<split>.json` nas rodadas, sem tocar em `gold_<split>.json`; tabela `f7_final_goldext_test`.
  - **Saídas:** a tabela nova e os números dos slides e do roteiro de fala.

### 3.5 APP e limites
- **APP:** camada de APP do SICAR/CAR, no download público por município (Extrema). Plano B: faixas de 30 m sobre a hidrografia (IBGE ou ANA) e raio de 50 m em torno das nascentes. Decisão de 25/11/2026: o aluno baixa o pacote do SICAR em `data/raw/sicar/`. O plano B usa a drenagem do serviço público da ANA (`consulta_geo/BHO_Trecho_Drenagem`, escala não informada). Atualização de 2026-12-01 (aprovada pelo aluno): o SICAR é baixado em GPKG (`data/raw/sicar/MG_Extrema_APP.gpkg`, camada `APP`); entram só as feições cujo `nom_tema` contém "Área de Preservação Permanente" (14 temas, inclusive "a Recompor"); entram também as APPs de Topos de Morro, de Declividades > 45° e de Veredas; ficam de fora só os 3 temas de nome curto "Vereda", "Área de topo de morro" e "Área de declividade maior que 45 graus", que são feições e não APP declarada (esclarecido pelo aluno em 2026-12-01).
- **Sub-bacia das Posses:** delimitação pelo MDE Copernicus GLO-30 (público), com preenchimento de depressões e D8 a partir do exutório confirmado pelo aluno (decisão de 25/11/2026). Aceite: área a ±10% de 1.196,7 ha e caixa a ≤0,005° da caixa da Embrapa (§9.4). A BHO da ANA não nomeia o Ribeirão das Posses. Plano B: polígono digitalizado a partir do mapa do programa. Histórico do P4 (2026-12-01/02): o 1º ponto do aluno caiu numa encosta do MDE e deu 0,6 ha (falhou no aceite); o exutório final (−46,23197; −22,83386) fica no canal das Posses do MDE e foi escolhido pelo aluno em 2026-12-02.

### 3.6 Volume estimado
- **Recortes:** 73 recortes de 224×224 intersectam o município (medido na F1). Isso dá 73 × 207 passos × ~1,35 MB por recorte e data ≈ **20 GB** sem compressão, e menos com Zarr comprimido.
- **Tokens do TerraFM:** 196×768 em fp16 ≈ 0,3 MB por recorte e data, o que deu **≈ 3,9 GiB (4 188 735 079 bytes, `du -sb`, medido em 2026-12-02)** em `data/tokens/` (73 recortes × 207 datas).
- **Inferência:** ~15 mil passagens do ViT-B, alguns minutos na RTX 2070. O gargalo é o download.

---

## 4. Modelo e comparações

### 4.1 Encoder: TerraFM-B congelado
- **Código:** `terrafm.py` copiado sem alterações para `src/terrafm_temporal/encoders/third_party/`, do commit `e245c347` (13/11/2026), com o LICENSE ao lado. Licença MIT para o código e os pesos; os trechos do DINO são Apache-2.0. Pesos: `MBZUAI/TerraFM`, arquivo `TerraFM-B.pth`.
- **Cuidados com o código público:**
  - `forward()` aceita **um sensor por vez** (2 canais = S1, 12 = S2) e devolve **só o CLS**.
  - Todos os métodos usam `is_l2a=False` (stem **L1C**) por padrão. Para L2A, passar `is_l2a=True`.
  - Os tokens de patch vêm de `get_intermediate_layers(x, n=1, is_l2a=True, norm=True)` (196×768) ou de `extract_feature(..., out_indices=[3,5,7,11], is_l2a=True)` (mapas 14×14). Sem `norm=True`, os tokens saem antes da LayerNorm final.
- **Normalização e ordem de bandas:** ambas são oficiais desde o commit `e245c347`. A entrada são DN brutos (refletância×10000, o DN do BDC sem aplicar a escala), normalizados com `normalize(x, "s2_l2a")`, na ordem `S2_BANDS` = `B01…B08, B8A, B09, B11, B12`, que é a mesma do BDC. O README desaconselha o z-score por conjunto de dados. A sondagem da seção 4.7 confirma essa escolha.
- **Validade do token:** ≥50% de pixels limpos no patch de 16×16 (`CLEAROB>0` e SCL ∉ {0,1,3,8,9,10}). Decisão de 2026-12-02: pixel limpo = o `valid` do cubo da F1 (inclui as 12 bandas > 0). Os tokens de todas as datas são gravados, com `token_valid` e `token_doy` (mediana de `doy` nos pixels válidos do patch), em `data/tokens/<recorte_id>.zarr`.

### 4.2 Modelo proposto P (TerraFM-Temporal)
Para cada posição de token (14×14 por recorte):
1. **Projeção:** 768 → d = 128.
2. **Codificação de data:** dia do ano **real da aquisição**, a mediana de `PROVENANCE` no patch, codificada por seno e cosseno, mais um embedding do ano.
3. **Sequência:** só os passos válidos (máscara), o que dá uma série irregular, na linha da taxonomia do PYRREGULAR.
4. **Codificador temporal:** um bloco Mamba de camada única (`mambapy`) com as mudanças do MambaSL que se aplicam aqui:
   - projeção de entrada convolucional com kernel proporcional ao comprimento;
   - sem o termo de *skip* D.
   Antes de implementar, conferir no repositório do MambaSL (MIT) como cada mudança foi feita.
5. **Pooling anual:** o *pooling* adaptativo multi-cabeça do MambaSL é aplicado **dentro da janela de cada ano**. Saem 9 embeddings anuais por token. É a adaptação que transforma a classificação da série inteira do MambaSL em saída por ano.
6. **Decodificador a 10 m:**
   - os mapas anuais 14×14×128 são reamostrados para 224×224;
   - eles são concatenados com a mediana anual das 12 bandas e do NDVI/NBR a 10 m;
   - 3–4 camadas convolucionais produzem um logit por pixel e ano.
7. **Perda:** entropia cruzada binária com peso de classe (`pos_weight`), mascarada onde o rótulo é inválido.

**Decisões de 2026-12-02 (F3):**
- **Atributos anuais:** 14 canais (12 bandas em refletância, NDVI e NBR), medianados sobre as datas válidas do ano; ano sem data válida recebe 0; gravados em float16.
- **P, data:** `Linear(2, d)` sobre (sen, cos) de 2π·`token_doy`/365, somada a `Embedding(9, d)` do ano, que vem de `date` (2017 → 0).
- **P, passos válidos:** os passos válidos de cada token são compactados para o início da sequência, em ordem temporal, com zeros no fim; o pooling ignora o preenchimento.
- **P, hiperparâmetros:** d = 128; kernel da convolução de entrada = `max(3, ceil(207/50))` = 5; `d_state` = 16; `expand_factor` = 1; `d_conv` = 4; `n_heads` = 8.
- **P, termo D:** o `mixer.D` do `mambapy` é trocado por um buffer de zeros (não treinável), equivalente a `use_D=0`.
- **P, pooling anual:** softmax mascarado nos passos válidos do ano, sobre o máximo das cabeças; o embedding é a soma ponderada dos estados ocultos; ano sem passo válido recebe um embedding aprendido de "ano vazio".
- **B3:** média dos tokens válidos (768) de cada ano, `Linear(768, 128)` e o mesmo decodificador de P.
- **Decodificador:** reamostragem bilinear (`align_corners=False`) de 14×14 para 224×224, concatenação com os 14 atributos e 3 × (`Conv3×3`(64) + `BatchNorm` + `ReLU`), seguidos de `Conv1×1` → 1 logit; o mesmo decodificador processa todos os anos.
- **Perda e seleção:** BCE com `pos_weight` = nº de pixels 0 / nº de pixels 1 em `train`, ignorando os pixels −1; a época escolhida é a de maior acurácia balanceada por pixel em `val`; o `test` não participa de nenhuma escolha.
- **R5:** depois da compactação, `kernel//2` passos de zero à direita antes da Conv1d (replicate), descartados depois; a borda direita não depende de T.
- **R6:** NDVI e NBR são calculados por data e depois medianados sobre as datas válidas do ano.
- **R7:** a Conv1d de entrada de P (kernel 5, não causal), aplicada à série compactada, deixa os 2 últimos passos válidos de um ano verem até 2 passos válidos do ano seguinte, de modo que o início do ano seguinte influencia o embedding do ano anterior. Aceito pelo aluno em 2026-12-03; o teste `test_mamba_head_cross_year_reach_is_bounded` limita o alcance a `kernel//2` passos.
- **R9:** a predição roda em fp32; com autocast fp16 os logits saíam NaN em Extrema. Aceito pelo aluno em 2026-12-03.

### 4.3 Pós-processamento
- **Ano de início:** a* = primeiro ano em que ŷ(a−1)=0 e ŷ=1 por **k=2** anos seguidos. Isso vale para os inícios de 2018 a 2024; k=3 entra como análise de sensibilidade.
- **Idade:** 2025 − a*. As áreas regeneradas antes de 2017 aparecem como "floresta estável", sem idade.
- **APP:** F_j é a fração de floresta da APP j em 2025. Gera-se um alerta quando F_j < λ, com λ ∈ {0,5; 0,7; 0,9} em análise de sensibilidade.

**Decisões de 2026-12-03 (F5):**
- **Unidade de APP:** o imóvel do CAR (`cod_imovel`), com as feições do SICAR que passam no filtro de tema da F1, recortadas às Posses; os pixels da unidade são os de centro dentro do polígono. Imóveis podem se sobrepor, e cada um é avaliado com todos os seus pixels.
- **Referência:** F_j^ref é calculada sobre o rótulo do MapBiomas em 2025 (`ref_year`), com a mesma conta de F_j.
- **Máscara comum:** F_j é a fração de pixels preditos floresta em 2025 entre os pixels da unidade com rótulo do MapBiomas ≠ −1 em 2025; a mesma máscara vale para todos os modelos e para a referência.
- **Mínimo de pixels:** uma unidade entra nas métricas com pelo menos `min_px` = 10 pixels válidos (0,1 ha); as excluídas são contadas e justificadas no `metrics.json`.
- **λ e k:** λ ∈ {0,5; 0,7; 0,9} são fixos e não são ajustados; a sensibilidade do ano de início usa k = 2 e k = 3 sobre o `yhat` de `pred_test/`.
- **Janela de `onset_year` com k = 3:** pela regra de `postprocess.py`, o ano `a` só conta se houver `k` anos de floresta a partir dele dentro da série 2017–2025; com k = 3 o último início possível é 2023, então a coluna 2024 de k = 3 na tabela de sensibilidade é zero por construção, e os totais por k não são comparáveis diretamente.

### 4.4 Baselines (alinhadas à pergunta de pesquisa do roteiro)
| Id | Método | Para quê |
|---|---|---|
| **B3** | TerraFM data a data: mesmos tokens e mesmo decodificador; a cabeça temporal é trocada pela média anual dos tokens válidos | Comparação central (H1): isola o efeito da modelagem temporal |
| **B2** | Rede temporal do zero: TempCNN por pixel sobre as 12 bandas e o NDVI da série anual (~23 passos) → floresta por ano | Mostra o valor do modelo de fundação |
| **B1** | Clássico: mediana anual de NBR/NDVI por pixel, limiar ajustado no treino e mesma regra de início; opcionalmente, segmentação com `ruptures` | Método clássico de segmentação temporal |
| **Ref** | MapBiomas comparado com os rótulos de referência | Qualidade do rótulo fraco |

**Decisões de 2026-12-03 (F4):**
- **B1:** NDVI e NBR anuais de `data/annual` (canais 12 e 13); o limiar t maximiza a acurácia balanceada nos pares (pixel, ano) rotulados de `train` (grade de −1 a 1, passo 0,005), o índice vem da `val` e a regra de início é a mesma da F3 (k=2). Sem `ruptures`. Um par sem nenhuma data válida tem NDVI = NBR = 0 e vira "não floresta"; `metrics.json` registra quantos pares estão assim.
- **B2:** TempCNN (Pelletier et al., 2019) reimplementada: 3 × (Conv1d 64, kernel 5 + BatchNorm + ReLU + Dropout 0,5) → FC 256 → 1 logit, igual para todos os anos. Entrada por pixel e ano: 23 composições em ordem de data, com 12 bandas em refletância, NDVI e a flag `valid`; passo inválido tem os 13 primeiros canais em 0, sem interpolação. Treino em pixels sorteados (semente 2026; 2048 por recorte de `train`, 1024 por recorte de `val`), BCE com `pos_weight`, AdamW; a época é escolhida pela acurácia balanceada da amostra de `val`, e a avaliação final usa todos os pixels.
- **P-LTAE (A2):** mesma entrada e mesma codificação de data de P; troca só o Mamba pelo L-TAE original (16 cabeças, d_k = 8, consulta mestra, MLP + LayerNorm), com softmax mascarado aos passos válidos do ano. Decodificador, perda e treino são os de P.
- **Ref:** a predição é o próprio rótulo do MapBiomas (classe 3 = floresta); o rótulo −1 vira 0 e `metrics.json` registra quantos pixels foram tratados assim. Nas métricas por pixel contra o MapBiomas a linha aparece como "—" (seria 1,0 por construção); as métricas nos pontos de referência valem quando o CSV estiver interpretado.
- **Tabela da F4:** colunas `modelo | rodada | bal_acc | f1_forest | n | ref_bal_acc | ref_f1 | ref_gain_f1 | ref_onset_exact | ref_onset_pm1 | ref_n`; P e B3 entram pelos `eval_*.json` da F3, sem nova predição; as colunas `ref_*` ficam "—" até a interpretação dos pontos; uma semente (2026), sem ajuste de hiperparâmetros olhando o `test`.

### 4.5 Métricas
- **Mapa anual:** F1 de floresta e acurácia balanceada nos pontos de referência e nos pixels do MapBiomas do teste.
- **Ganho:** F1 nos pontos do estrato "ganho".
- **Ano de início:** acurácia exata e com tolerância de ±1 ano.
- **APP:** erro absoluto de F_j em relação à referência e concordância do alerta.
- **Variabilidade:** P e B3 com 3 sementes, se houver tempo, relatando média ± desvio.

Na F3, as métricas por pixel são calculadas contra o MapBiomas (`val` e `test`); as métricas nos pontos de referência rodam quando o CSV estiver interpretado.

### 4.6 Ablações, em ordem de prioridade
- **A1 — data:** dia real (`PROVENANCE`) × data nominal da composição × sem codificação de data. *Na série de composições, é o que liga o projeto ao PYRREGULAR.*
- **A2 — codificador:** Mamba (MambaSL) × L-TAE. A versão com L-TAE equivale ao protocolo do PANGAEA.
  - *Decisão do aluno, 2026-12-03:* a A2 segue a leitura (a): L-TAE original com a mesma codificação de data de P, e não o protocolo do PANGAEA (sem codificação de data, d_k = 4, GroupNorm). Assim a diferença entre P e P-LTAE é atribuível só ao codificador temporal.
- **A3 — máscara:** descartar os passos inválidos × mantê-los com nuvem.
- **Extensões, só se os marcos forem cumpridos:**
  - **E1:** saída como classe de trajetória (MambaSL quase sem mudanças);
  - **E2:** Sentinel-1 RTC (Planetary Computer) com fusão tardia dos tokens S1 e S2;
  - **E3:** frações de rótulos de referência;
  - **E4:** série por aquisição (cenas `S2_L2A`).

**Decisões de 2026-12-03 (F5):**
- **A1, data nominal (`date_mode: nominal`):** o dia do ano de cada passo é o de `date[t]`, o mesmo para todos os tokens da data; os passos válidos e o embedding do ano não mudam.
- **A1, sem data (`date_mode: none`):** a cabeça não aplica a codificação de data (tira sen/cos e o embedding do ano); a entrada do Mamba é só a projeção 768 → 128. Os módulos `doy_proj` e `year_emb` continuam existindo, sem uso, para manter as chaves do `state_dict`; o pooling anual segue usando `year_idx` como máscara.
- **A3, manter os passos (`mask_mode: keep`):** os 207 passos entram na sequência (`valid` verdadeiro em todos); um token com `token_doy` = −1 recebe o dia nominal de `date[t]`, e os demais mantêm o dia real. Decodificador e atributos anuais não mudam.
- **A1 e A3, protocolo:** cada variante roda uma vez, com a semente 2026 e sem ajuste de hiperparâmetros, e é comparada ao P de semente 2026 da F3 numa tabela de ablações à parte, junto com o P-LTAE (A2).
- **Sementes:** 2027 e 2028 para P e B3, com a configuração da F3; a tabela final relata média ± desvio padrão amostral (ddof = 1) das 3 sementes e o número de sementes. P-LTAE, B2, B1 e Ref ficam com uma semente.

### 4.7 Verificação de sanidade (antes de treinar qualquer coisa)
- **Teste:** sondagem linear (regressão logística) sobre os tokens de **uma data**, com o rótulo "fração de floresta do MapBiomas no patch > 0,5". Decisão de 2026-12-02: a data é 2024-07-27 (estação seca, fração válida média 1,000), fixada antes de qualquer rodada; ajuste no `train` e avaliação no `val`, sem ler o `test`; rótulo = classe 3 sobre os pixels com classe ≠ 0, com ≥ 50% do patch rotulado.
- **Critério:** a acurácia balanceada deve ficar claramente acima de 0,5 (meta: > 0,8). Essa verificação confirma a normalização oficial e a ordem das bandas.
- **Se falhar:** parar e investigar antes de seguir. A refletância ×1e-4 e o z-score por banda entram só como diagnóstico.

---

## 5. Estrutura do repositório

```
ProjetoFinalRNAP_UnB2026/
├── CLAUDE.md                     # instruções para o Claude Code
├── README.md                     # como reproduzir
├── environment.yml, environment-cu130.yml, pyproject.toml
├── .gitignore                    # data/, outputs/, *.pth, *.zarr
├── configs/
│   ├── aoi.yaml                  # Extrema, Posses, buffers, anos
│   ├── data.yaml                 # BDC, bandas, MapBiomas, caminhos
│   ├── data_gold50.yaml          # amostra de 50 pontos de referência (§3.4)
│   ├── probe.yaml, train.yaml, analysis.yaml, paper.yaml
│   └── model/{terrafm,p_mamba,p_ltae,b1,b2,b3,ref_mapbiomas,p_mamba_a1_nominal,p_mamba_a1_nodate,p_mamba_a3_keep}.yaml
├── src/terrafm_temporal/
│   ├── data/      (bdc.py, mapbiomas.py, app.py, tiling.py, watershed.py, reference.py, reference_blind.py,
│   │               reference_chips.py, dataset.py, tokens.py, annual.py, pixels.py)
│   ├── encoders/  (terrafm_wrapper.py, third_party/terrafm.py)
│   ├── models/    (model.py, temporal_mamba.py, ltae.py, decoder.py, baselines.py)
│   ├── train.py, evaluate.py, postprocess.py, probe.py, app_report.py, utils.py
├── scripts/
│   ├── 00_download_weights.py
│   ├── 01_download_bdc.py   02_labels_mapbiomas.py   03_app_layers.py   03b_reference_points.py
│   ├── 03c_reference_blind.py 03d_reference_chips.py
│   ├── 04_extract_tokens.py 05_sanity_probe.py       05b_annual_features.py 05c_pixel_samples.py
│   ├── 06_train.py          07_evaluate.py           07b_onset_sensitivity.py 07c_final_table.py
│   ├── 08_app_report.py     09_figures.py            10_paper_assets.py
├── tests/                        # testes rápidos com 1 recorte × 1 ano e testes de aceite das fases
├── docs/
│   ├── PLANO_IMPLEMENTACAO.md    # este arquivo
│   ├── registro_uso_ia_claude_code.md
│   ├── relatorio_uso_ia/         # relatório de uso de IA (LaTeX)
│   └── roteiro/ (roteiro_projeto2.tex, .pdf)
├── article/                      # artigo IEEE (LaTeX)
├── slides/
├── data/      (fora do git)
└── outputs/   (fora do git: runs/<data>_<nome>/{config.yaml, metrics.json, logs})
```

---

## 6. Metodologia de trabalho com o Claude Code

**Ciclo de cada tarefa** (uma tarefa = um item do cronograma):
1. **Planejar:** abrir o Claude Code no modo de planejamento e pedir o plano da tarefa, citando a seção deste documento. Revisar o plano antes de aceitar.
2. **Implementar** em pequenos passos. Cada script lê um YAML de `configs/` e não usa caminhos absolutos no código.
3. **Testar rápido:** rodar sempre primeiro no mini-AOI (1 recorte × 1 ano) e depois na área toda.
4. **Rodar de verdade:** treinos e downloads longos rodam em segundo plano. Os logs vão para `outputs/runs/...`, e o Claude Code lê os logs; não os resume de memória.
5. **Commit** com mensagem clara, um por tarefa concluída.
6. **Registro de IA:** ao fim de cada sessão, acrescentar uma entrada em `docs/registro_uso_ia_claude_code.md`. Esse registro vai para o relatório de 2 páginas.

**Regras** (repetidas no `CLAUDE.md`):
- Fazer só o que a tarefa pede. Mudança de escopo é discutida e registrada aqui primeiro.
- Números de resultado vêm só de arquivos em `outputs/`, nunca de estimativa.
- Registrar configuração, semente e hash do commit em cada experimento.

**Agentes do projeto** (`.claude/agents/`):
- **`orchestrator` (Opus):** executa, com `superpowers:subagent-driven-development`, um plano de fase aprovado em `docs/superpowers/plans/`. Trabalha numa branch `fN-<nome>` e para nos pontos que exigem o aluno.
- **`geo-data` (§3) e `model-engineer` (§4), ambos Sonnet:** implementam e testam só no mini-AOI. A rodada completa é feita pela sessão principal, em segundo plano.
- **`results-auditor`:** só lê. Roda antes de C3, C4 e da entrega.

Cada uso entra no registro de IA com o modelo de cada agente.

**Prompts sugeridos por fase:**
- **F0:** "Leia docs/PLANO_IMPLEMENTACAO.md. Crie a estrutura do repositório da seção 5, o environment.yml da seção 2 e o .gitignore. Não implemente lógica ainda."
- **F0:** "Implemente encoders/terrafm_wrapper.py conforme a seção 4.1: carregar TerraFM-B, forward L2A com is_l2a=True e saída de tokens 196×768. Teste com tensor aleatório e com 1 recorte real."
- **F1:** "Implemente data/bdc.py e scripts/01_download_bdc.py (seção 3.2) para baixar o mini-AOI de 2024 e salvar em Zarr. Depois rode para Extrema 2017–2025 em segundo plano."
- **F2:** "Implemente 04_extract_tokens.py e 05_sanity_probe.py (seções 4.1 e 4.7) e confirme a normalização oficial (`normalize(x, "s2_l2a")`)."
- **F3:** "Implemente B3 e P (seções 4.2 a 4.4) com treino em Extrema, validação por blocos e teste nas Posses. Comece pelo mini-AOI."

---

## 7. Cronograma (24/11 a 14/12)

| Datas | Fase | Entregas | Marco |
|---|---|---|---|
| 24–25/11 | **F0 Ambiente** | Ambiente conda, repositório git e GitHub, CLAUDE.md, wrapper do TerraFM, conferência das pendências da seção 9 | — |
| 25–28/11 | **F1 Dados** | Polígonos de Extrema, Posses e APP; download do cubo BDC; recortes; MapBiomas alinhado; **início dos rótulos de referência** | **C1 (27/11):** 1 recorte real → tokens 14×14×768 |
| 28–30/11 | **F2 Embeddings** | Tokens pré-calculados, sondagem de sanidade, classe Dataset, divisão espacial | **C2 (30/11):** sanidade > 0,8 e dataset pronto |
| 01–04/12 | **F3 Modelos** | B3 e P (Mamba) treinados, pós-processamento, script de avaliação | **C3 (04/12):** primeira tabela P × B3; referência concluída |
| 04–07/12 | **F4 Baselines** | B1, B2 e P com L-TAE (A2); Ref MapBiomas × referência | — |
| 08–10/12 | **F5 Análise** | A1 e A3, sementes, indicador por APP, figuras; **congelar resultados em 10/12** | **C4 (10/12):** tabela final |
| 10–14/12 | **F6 Escrita** | Artigo IEEE (6–8 p.), 4 slides, relatório de IA (2 p.), README | **C5 (14/12):** entrega |

**Paralelismo:**
- Os rótulos de referência são interpretados em sessões curtas entre 26/11 e 04/12, enquanto downloads e treinos rodam.
- Introdução e trabalhos relacionados do artigo vêm do roteiro. A seção de método é escrita durante F3–F4.

**Regra de corte:** se C2 atrasar mais de 2 dias, cortar A3, B1-ruptures e as extensões. Se C3 atrasar, P usa só L-TAE e o Mamba fica como ablação.

**Decisões de 2026-12-06 (F6):**
- Escrever o artigo sem os pontos de referência; depois, em 2026-12-07, a avaliação nos 50 pontos entrou no artigo (PR #11, §3.4).
- A IA rascunha todo o texto (artigo, relatório, README) e o aluno revisa e reescreve.
- Compilação no Overleaf, sem instalar TeX.
- Slides fora da F6 (feitos depois, PRs #9 e #12).
- Artigo em português.
- Referências: as do roteiro mais o Brazil Data Cube (Ferreira et al., 2020) e o CAR/SICAR (página oficial), conferidas na fonte.
- 2026-12-07: nenhuma referência nova da busca no FastTrack; olofsson2014 removida; pcj_conservador corrigida pelo título do PDF real; silva2020 com primeiro autor Silva Junior; SICAR com a URL https://consulta.car.gov.br/geoservices e acesso em 4 dez. 2026; a bibliografia fica com 29 entradas.
- 2026-12-07: o artigo foi cortado para o limite de 8 páginas; link do repositório https://github.com/Jibabk/ProjetoFinalRNAP_UnB2026 na Seção IV, frase de objetivo na Conclusão e Turma 01 no bloco de autor.
- 2026-12-07: o parágrafo de Uso de IA do artigo lista só as ferramentas; o relatório de IA usa só docs/registro_uso_ia_claude_code.md, sem o registro do Claude Cowork (limitação declarada); os \pendente de verificação humana do relatório ficam, por decisão do aluno.
- 2026-12-07: o README (Task 7) foi adiado pelo aluno.
- 2026-12-09: o artigo e o relatório de IA foram entregues pelo aluno e não mudam mais. Pelo prazo, ficaram sem conferência na F6 o número de páginas do artigo depois do corte, as 2 páginas do relatório e a revisão final da branch antes da entrega.
- 2026-12-09: o README foi integrado (PRs #14 e #15). A revisão final da F6 foi feita depois da entrega; as correções de documentação (README, §1, §5 e roteiro de fala) entraram no PR seguinte, e os achados sobre o artigo e o relatório entregues ficam só como registro.

---

## 8. Riscos e planos B

| Risco | Sinal | Plano B |
|---|---|---|
| BDC exige token ou está lento | Falha no download de teste (F0) | Registrar token gratuito; baixar só o mini-AOI enquanto isso; reduzir para 1 composição por mês |
| MapBiomas só pelo GEE | Download suspenso | Conta GEE gratuita; plano B: coleção anterior no bucket público |
| Normalização errada do TerraFM | Sanidade < 0,7 | Testar outras escalas e ordem de bandas; consultar as issues do repositório |
| Poucos eventos de regeneração em 2017–2025 | Poucos pixels de ganho no MapBiomas | Sobreamostrar o ganho no treino; relatar a limitação; usar k=2 |
| Silvicultura confundida com floresta | Erros no estrato silvicultura | Rótulo explícito (classe 9 = 0); relatar a matriz de confusão por estrato |
| Rótulo de 30 m × saída de 10 m | Bordas ruidosas | Avaliar nos pontos de referência; perda opcional que ignora bordas de classe |
| `mambapy` lento | Época > 15 min | Reduzir d e T; L-TAE como principal; WSL2 com `mamba-ssm` |
| GPU de 8 GB insuficiente | Falta de memória | Tokens pré-calculados, fp16, lotes de recortes menores, acumulação de gradiente |
| Tempo | Marcos atrasados | Regra de corte da seção 7 |

---

## 9. Pendências a verificar na Fase 0
1. Se o BDC exige token para baixar os assets do `S2-16D-2` e qual a forma de uso. → **Resposta (2026-11-25):** não exige. Um GET parcial (`Range: bytes=0-16383`) do COG `S2-16D_V2_029030_20240727_B04.tif` respondeu 206 sem token. Fonte: https://data.inpe.br/bdc/data/s2-16d/v2/029/030/2024/07/27/S2-16D_V2_029030_20240727_B04.tif
2. O caminho do MapBiomas Coleção 11: asset no GEE, os anos (inclui 2025?) e as regras de exportação. → **Resposta (2026-11-25):** a Coleção 11 cobre 1985–2025, **inclusive 2025**. O asset de integração é `projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_coverage_v3`, com períodos de 1985 a 2025 (Fonte: https://github.com/mapbiomas/user-toolkit/blob/8031173bc59f4df5a0142e79ab7750701a6f37f8/data/collections-lulc.js#L453-L472). As bandas anuais têm o prefixo `classification_`, como em `classification_2025` (Fonte: https://github.com/mapbiomas/user-toolkit/blob/8031173bc59f4df5a0142e79ab7750701a6f37f8/mapbiomas-user-toolkit-lulc.js#L172-L176). O toolkit lista Brasil 11.0 como 1985–2025 e diz que os períodos são lidos das bandas do asset (Fonte: https://github.com/mapbiomas/user-toolkit/blob/8031173bc59f4df5a0142e79ab7750701a6f37f8/README.md). O ATBD da Coleção 11 também dá 1985–2025 a 30 m (Fonte: https://brasil.mapbiomas.org/wp-content/uploads/sites/3/2026/08/ATBD-General-Collection-11-versao-1.pdf). O id do asset foi lido do toolkit e **não foi consultado no GEE**, porque isso exige conta. A página do catálogo do GEE em `.../brazil/lulc/v1` termina em 2024 e cita a Coleção 10, então não contradiz (Fonte: https://developers.google.com/earth-engine/datasets/catalog/projects_mapbiomas-public_assets_brazil_lulc_v1). A exportação do recorte de Extrema exige a conta GEE do aluno e fica para a F1, quando o `scripts/02_labels_mapbiomas.py` fixa as regras (escala de 30 m, recorte e CRS).
3. A ordem das bandas do Major-TOM L2A e se ela coincide com a do BDC: `B01…B08, B8A, B09, B11, B12`. → **Resposta (2026-11-25):** coincide. O `S2_BANDS` do `terrafm.py` é `B01…B08, B8A, B09, B11, B12`, igual à ordem do BDC. A ordem interna do Major-TOM não foi conferida, porque o upstream documenta a entrada do modelo. Fonte: https://github.com/mbzuai-oryx/TerraFM/blob/e245c347ab1ef94e8d14b40dcd5f12d310b03f32/terrafm.py#L29
4. A disponibilidade da camada de APP do SICAR para Extrema e o polígono da sub-bacia das Posses. → **Resposta (2026-11-25), parcial:** a camada de APP existe no SICAR, mas o conteúdo do pacote municipal e o nível Otto das Posses ficam para a F1. **SICAR:** a página de downloads por UF, a única ligada no menu atual, oferece "Área de Preservação Permanente" (`APPS`), `HIDROGRAFIA`, `AREA_IMOVEL` e outras camadas (Fonte: https://consultapublica.car.gov.br/publico/estados/downloads). A página por município ainda lista Extrema (código IBGE 3125101) com botões de Shapefile e CSV, mas o link do menu para ela está comentado no HTML (Fonte: https://consultapublica.car.gov.br/publico/municipios/downloads?sigla=MG). O dicionário de dados oficial lista APP entre os temas (Fonte: https://consultapublica.car.gov.br/publico/municipios/pdfDicionarioDados). **Restrição:** o modal de download da página por município pede um e-mail e um captcha de imagem com diferenciação de maiúsculas e minúsculas; a página por UF não foi testada quanto a isso. Nenhum pacote do SICAR foi baixado. Sem cookie de sessão, a página por UF (Fonte: https://consultapublica.car.gov.br/publico/estados/downloads) e a página por município (Fonte: https://consultapublica.car.gov.br/publico/municipios/downloads?sigla=MG) redirecionam em laço. **Não verificado:** se o pacote municipal traz a APP. Na F1 o aluno baixa o pacote de Extrema ou a camada `APPS` de MG, recorta para Extrema e confere. **Posses:** as ottobacias da ANA (BHO) são públicas em GeoPackage, sem login. Os níveis Otto 1–7 estão em https://metadados.snirh.gov.br/geonetwork/srv/api/records/b228d007-6d68-46e5-b30d-a1e191b2b21f (o `nivel_07` tem 3.560.329.216 bytes). As áreas de drenagem da BHO 2017 50k estão em https://metadados.snirh.gov.br/geonetwork/srv/api/records/4fd91f0d-f34f-4fca-a961-c2dcb3e0446e (o `area_drenagem` tem 699.412.480 bytes). **O nível Otto que contém a sub-bacia não foi identificado**, porque isso exige baixar os arquivos e cruzar com o exutório do Ribeirão das Posses. Isso fica para a F1. Se nenhuma ottobacia ou agregado de ottobacias casar, vale o plano B do §3.5 (polígono digitalizado do mapa do programa). Para conferir o polígono: a sub-bacia tem 1.196,7 ha, entre 46°13'14,37" e 46°15'45,07" O e entre 22°49'46,71" e 22°53'39,14" S (Fonte: https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/1130405/1/Gomes-perdas-agua-2020.pdf). O material do comitê PCJ dá "1200 ha" (Fonte: https://www.comitespcj.org.br/images/Download/Programa-Conservador-Aguas_Extrema-MG.pdf). → **Atualização (F1, 2026-12-02):** a sub-bacia das Posses tem `POSSES area_ha=1200.0`, com caixa `bbox=-46.26349,-22.89441,-46.22320,-22.83204` (outputs/logs/f1_posses.log); a camada de APP vem do SICAR, com `APP area_ha=1527.0 source=sicar` (outputs/logs/f1_app.log). O 1º ponto de exutório falhou (0,6 ha) e o exutório final (−46,23197; −22,83386) foi escolhido pelo aluno em 2026-12-02.
5. O arquivo do modelo no repositório do MambaSL: como foram feitos o kernel escalado, a remoção do D e o pooling adaptativo. → **Resposta (2026-11-25):** as três mudanças existem no commit `3b319dce2f03df0356301d2aa524bc7857518981` (HEAD da `main`, licença MIT), no modelo `models/MambaSingleLayer.py` e no bloco `layers/MambaBlock.py`. **(a) Kernel proporcional ao comprimento:** a projeção de entrada é uma `Conv1d` (`padding='same'`, `padding_mode='replicate'`, sem viés) cujo tamanho de kernel é o argumento `d_kernel`, alimentado por `configs.num_kernels` (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/models/MambaSingleLayer.py#L11-L24 e, na construção, #L58-L60). A razão vem do gerador de scripts da configuração proposta: `num_kernels = max(3, ceil(seq_len / 50))`, ou seja, 2% do comprimento da série, com mínimo 3 (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/scripts_classification/01-make_scripts/make_cls_script%20(_MambaSL).py#L204-L205). O padrão de `run.py` (`num_kernels=6`, "for Inception") não é o usado pelo MambaSL (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/run.py#L45). **(b) Remoção do D:** `Mamba_TimeVariant` só cria o parâmetro `D` se `use_D` for verdadeiro; senão `self.D = None`, e o `selective_scan_fn` recebe esse `None` (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/layers/MambaBlock.py#L148-L155 e #L253-L264). O modelo repassa `use_D=bool(configs.use_D)` (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/models/MambaSingleLayer.py#L64-L75), e a configuração proposta fixa `use_D = 0` (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/scripts_classification/01-make_scripts/make_cls_script%20(_MambaSL).py#L39). **(c) Pooling adaptativo multi-cabeça (`mamba_projection_type='gating'`):** `attn_weight` é `Linear(d_model, n_heads)` seguido de `AdaptiveMaxPool1d(1)` (máximo sobre as cabeças, por passo) e `Softmax(dim=1)` (sobre o tempo), com pesos zerados e viés 1 na inicialização (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/models/MambaSingleLayer.py#L97-L105). No `forward`, o logit por passo, mascarado por `x_mark_enc`, é multiplicado pelos pesos e somado no tempo, o que dá um logit por série (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/models/MambaSingleLayer.py#L152-L161). **Hiperparâmetros:** kernel = `max(3, ceil(seq_len/50))` (acima); `d_conv=4`, `expand=1` e `use_D=0` fixos, e `d_model` ∈ {32, 64, 128, 256, 512, 1024} e `d_ff` (estado SSM) ∈ {1, 2, 4, 8, 16} varridos (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/scripts_classification/01-make_scripts/make_cls_script%20(_MambaSL).py#L30-L40). **O número de cabeças não é fixado no script nem na configuração dos dados do MambaSL; vale o padrão `n_heads=8` de `run.py`** (Fonte: https://github.com/yoom618/MambaSL/blob/3b319dce2f03df0356301d2aa524bc7857518981/run.py#L51). **Ressalvas para a F3:** o `MambaBlock.py` importa `mamba_ssm` (L9), então só as ideias são reaproveitadas, e o `mambapy` precisa ser conferido quanto ao `D`; o softmax do pooling não é mascarado nos passos de preenchimento (só o logit é), de modo que a janela anual com passos inválidos exige máscara própria; e o MambaSL classifica a série inteira, sem janela anual, que é adaptação deste projeto.
6. A área exata do município e o número final de recortes, para recalcular o volume de dados. → **Resposta (2026-11-25), parcial:** a área oficial é **244,575 km²** (Censo 2022, SIDRA 4714, variável 6318) (Fonte: https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/6318?localidades=N6%5B3125101%5D). A malha municipal do IBGE tem bbox de −46,3842 a −46,1675 em longitude e de −22,9052 a −22,7185 em latitude (Fonte: https://servicodados.ibge.gov.br/api/v3/malhas/municipios/3125101?formato=application/vnd.geo+json). Uma busca STAC na coleção `S2-16D-2`, com esse polígono e a data 2024-07-27, devolveu **4 tiles**: `029029`, `029030`, `030029` e `030030`, ou seja, os itens `S2-16D_V2_<tile>_20240727`. Os dois tiles ao norte, `029029` e `030029`, também são tocados pelo município (Fonte: https://data.inpe.br/bdc/stac/v1/collections/S2-16D-2/items/S2-16D_V2_029029_20240727). O **número de recortes de 224×224 não foi calculado**. Ele sai na F1, pelo `tiling.py`, e a estimativa do §3.6 só é revista depois disso. → **Atualização (F1, 2026-12-02):** `n_recortes=73` recortes de 224×224 que intersectam o município (outputs/logs/f1_mapbiomas.log, linha `LABELS n_recortes=73 years=2017-2025`); a divisão espacial deu `SPLIT train=46 val=15 test=12` (outputs/logs/f1_posses.log).
