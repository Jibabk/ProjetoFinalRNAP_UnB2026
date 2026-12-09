# Registro de uso de IA — Claude Code (Projeto 2, RNAP 2026/2)
Aluno: Jean · Disciplina: Redes Neurais e Aprendizado Profundo (UnB) · Prof. Díbio
Objetivo: documentar de forma específica e detalhada o uso de modelos de IA no desenvolvimento do projeto. As entradas novas entram no final, e as antigas não são editadas.

## Ferramentas e modelos de IA utilizados (resumo)
| Ferramenta / modelo | Fornecedor | Para que foi usada |
|---|---|---|
| Claude Code (extensão do VS Code), modelo `claude-opus-5-5` | Anthropic | Planejamento e configuração dos agentes do projeto |
| Subagentes do Claude Code, alias `sonnet` (Claude Sonnet 5.5, conforme o `Co-Authored-By` dos commits) | Anthropic | Implementação e revisão de cada tarefa da F0 |
| Subagente `web-fetch` do Claude Code, alias `haiku` | Anthropic | Tentativa de ler PDFs de fontes na F0 (sem sucesso) |

## Entradas

### [2026-11-25] Configuração dos subagentes e do orquestrador do Claude Code
- **Etapa:** ambiente
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5`.
  - No planejamento, a IA também usou o subagente `web-fetch`, para ler a documentação do Claude Code (`code.claude.com/docs/en/sub-agents` e `/settings`), e a ferramenta `advisor`, para pedir uma segunda opinião sobre a abordagem.
  - Skills consultadas: `brainstorming`, `subagent-driven-development`, `using-git-worktrees` e `writing-plans`, do plugin superpowers 7.0.2, e `registro-uso-ia`.
- **Pedido do aluno:**
  - ler o plano de implementação e, antes de começar, ajudar a configurar agentes que o auxiliem;
  - em seguida, usar o superpowers para configurar também um orquestrador Opus para o projeto.
- **O que a IA fez:**
  - Leu `docs/PLANO_IMPLEMENTACAO.md`, `CLAUDE.md` e os arquivos do superpowers: `SKILL.md`, `implementer-prompt.md`, `references/final-review.md` e `scripts/sdd-workspace` do `subagent-driven-development`; `references/claude-code-tools.md`; `using-git-worktrees`; e `writing-plans`.
  - Fez duas perguntas ao aluno:
    - quais papéis de agente ele queria; escolhidos: auditor de resultados, dados geoespaciais e modelo e treino;
    - onde rodar o orquestrador; escolhido: como subagente.
  - Escreveu o plano no modo de planejamento, e o aluno o aprovou.
  - Criou quatro arquivos em `.claude/agents/`:
    - `orchestrator.md`, com `opus`;
    - `geo-data.md`, `model-engineer.md` e `results-auditor.md`, com `sonnet`.
  - Acrescentou o parágrafo "Agentes do projeto" ao §6 de `docs/PLANO_IMPLEMENTACAO.md`.
  - Validou o frontmatter dos quatro arquivos com PyYAML, usando o Python do sistema.
  - Depois da revisão pelo `advisor`, fez dois ajustes:
    - o `orchestrator` agora também para quando o repositório não tem commits;
    - o `geo-data` e o `model-engineer` ganharam a ferramenta `Skill`, para carregar o `test-driven-development` quando um plano exigir. Essa ferramenta não constava do plano aprovado.
  - Criou este arquivo de registro.
- **Resultado:**
  - quatro agentes em `.claude/agents/`, com frontmatter YAML válido (nome, descrição, ferramentas e modelo);
  - §6 do plano atualizado.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - Esta sessão não reconheceu os agentes novos e respondeu `Agent type 'results-auditor' not found`. A causa provável é que a pasta `.claude/agents/` foi criada depois do início da sessão. Por isso, as verificações 1 a 3 do plano ficam pendentes até o Claude Code ser reaberto:
    1. `/agents`;
    2. o auditor sem `outputs/`;
    3. o orquestrador sem git.
  - Não foi testado se o aninhamento orquestrador → implementador funciona nesta instalação. A documentação informa até 3 níveis.
  - Parte da resposta do `web-fetch` sobre o aninhamento de subagentes veio como resumo da página, não como texto literal.
  - Decisões tomadas pela IA, e não pelo aluno:
    - branch por fase sem worktree;
    - `sonnet` para os implementadores;
    - `scripts/09_figures.py` atribuído ao `model-engineer`, embora o plano aprovado citasse só `04–08`;
    - tarefas de infraestrutura (estrutura, `environment.yml`, `.gitignore`, README) atribuídas ao `general-purpose`.
  - O registro principal no Projeto "TCC Jean" (`claude/registro-uso-ia.md`) não foi atualizado nesta sessão. As ferramentas `project_read` e `project_write` não estão disponíveis no Claude Code, e o `SendToProject` só envia mensagens a Projetos do claude.ai/code: não lê nem grava arquivos.

### [2026-11-25] Plano da Fase F0 com a skill writing-plans
- **Etapa:** ambiente
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5`.
  - Também usou a ferramenta `advisor`, para pedir uma segunda opinião antes de escrever o plano, e a skill `superpowers:writing-plans` (plugin superpowers 7.0.2).
- **Pedido do aluno:**
  - "escreva o plano F0 com o writing-plans";
  - depois de revisar o plano: seguir o nome do repositório no GitHub; a outra máquina é uma RTX 2070; commitar; instalar o Miniforge.
- **O que a IA fez:**
  - Leu `docs/PLANO_IMPLEMENTACAO.md`, `CLAUDE.md`, os quatro agentes de `.claude/agents/` e este registro.
  - Fez verificações de leitura (nenhum arquivo do projeto foi alterado, exceto os dois citados abaixo):
    - `git status` e `git log`: 1 commit; remote `Jibabk/RNAP_UnB2026`;
    - `nvidia-smi` e Win32_VideoController: a GPU é uma GTX 1650 de 4 GB;
    - conda: não está instalado;
    - TerraFM no GitHub (`gh api`): o commit `e245c347` (13/11/2026) trouxe `normalize()`, `is_l2a` nos métodos e a licença MIT;
    - API do Hugging Face: sha256 e tamanho de `TerraFM-B.pth`;
    - STAC do BDC: um GET parcial de um COG respondeu 206 sem token;
    - índice de wheels do PyTorch, PyPI do `mambapy` e código do `mamba.py` no GitHub;
    - API de malhas do IBGE: bbox de Extrema;
    - escolha do ponto do mini-AOI dentro do município e do tile 029030;
    - `winget search miniforge`.
  - Os arquivos baixados ficaram só no scratchpad da sessão, fora do repositório.
  - Fez quatro perguntas ao aluno:
    - normalização: escolhida a `normalize` oficial;
    - atualizar a documentação: escolhido sim, numa tarefa da F0;
    - máquina: desenvolver e testar nesta e executar em outra;
    - recorte real na F0: escolhido sim, como teste de rede.
  - Criou `docs/superpowers/plans/2026-11-25-f0-ambiente.md`, com 8 tarefas.
  - Depois da revisão do `advisor`, ajustou o plano:
    - a Tarefa 1 também corrige o prompt da F2 no §6;
    - a regra `.gitignore` ganhou âncora (`/data/`).
  - Com as respostas do aluno, fixou no plano a RTX 2070 Max-Q de 8 GB como máquina de execução e `Jibabk/RNAP_UnB2026` como nome do repositório.
  - Instalou o Miniforge3 26.9.4-2 com `winget install --id CondaForge.Miniforge3 -e --scope user --silent`:
    - pasta `C:\Users\jeanb\miniforge3`;
    - `conda 26.9.4`, com o canal `conda-forge`.
  - Tentou rodar `conda init powershell bash`, mas o classificador do modo automático do Claude Code negou a ação, porque ela altera os perfis do shell. A IA não tentou contornar o bloqueio.
  - Acrescentou esta entrada e fez o commit do plano e do registro na `main`.
- **Resultado:**
  - o plano da F0 está salvo e aprovado pelo aluno, mas ainda não foi executado;
  - o Miniforge está instalado, porém o `conda` ainda não está no PATH.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - Os valores fixados no plano foram lidos das fontes em 25/11/2026 e podem mudar: versões, hashes e o ponto do mini-AOI.
  - Não foi verificado se o ponto do mini-AOI fica fora das Posses + 500 m. Isso fica para a F1.
  - O roteiro entregue cita o repositório `Jibabk/ProjetoFinalRNAP_UnB2026`, mas o aluno escolheu manter `Jibabk/RNAP_UnB2026`. O roteiro não foi alterado.
  - O `conda init` está pendente: o aluno precisa rodá-lo e reabrir o VS Code antes de executar o plano.
  - Decisões técnicas tomadas pela IA, e não pelo aluno:
    - `norm=True` nos tokens;
    - `torch==2.14.1+cu126`;
    - `earthengine-api` incluído e `planetary-computer` excluído;
    - `pyproject.toml`, `configs/model/terrafm.yaml` e `scripts/00_download_weights.py`, fora do §5;
    - âncora `/data/` no `.gitignore`.

### [2026-11-25] Execução do plano da F0 pelo orquestrador
- **Etapa:** ambiente
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5` na sessão principal.
  - A sessão principal despachou o agente `orchestrator` (`claude-opus-5-5`). Ele seguiu a skill `superpowers:subagent-driven-development` e consultou 3 vezes a ferramenta `advisor`.
  - O orquestrador fez 20 despachos de subagentes (lista abaixo). A sessão principal usou a skill `registro-uso-ia` e a ferramenta `Monitor`.
- **Pedido do aluno:**
  - "execute o plano docs/superpowers/plans/2026-11-25-f0-ambiente.md com o orchestrator";
  - depois: "ok, me avise quando terminar".
- **O que a IA fez:**
  - **Sessão principal, antes do despacho:**
    - leu o início do plano e o `.claude/agents/orchestrator.md`;
    - verificou que o `conda` não está no PATH dos shells, mas responde pelo caminho completo `C:\Users\jeanb\miniforge3\Scripts\conda.exe` (`conda 26.9.4`);
    - despachou o orquestrador com esse contexto. A instrução foi chamar o conda pelo caminho completo, sem alterar o PATH do sistema nem o perfil.
  - **Orquestrador, primeira etapa:**
    - criou a branch `f0-ambiente`;
    - executou as Tarefas 1, 2, 3 (Passos 1–5), 6 e 7, com um implementador e um revisor por tarefa;
    - parou na parada obrigatória 5, o download dos pesos.
  - **Sessão principal, download dos pesos:**
    - leu `scripts/00_download_weights.py` e `download_file` (`src/terrafm_temporal/utils.py`);
    - rodou o download em segundo plano, com log em `outputs/logs/f0_download_weights.log`, e acompanhou o tamanho do `.part` com um monitor;
    - conferiu com `sha256sum`: `8bdb6a4cfd707a09d79f4790119daa9d76bb316b6ea756c6eb305f99d1797a06`, 451862010 bytes, iguais aos fixados no plano.
  - **Orquestrador, retomada:**
    - Tarefa 3, Passo 7: `1 passed`, rodado pelo implementador da Tarefa 4;
    - Tarefas 4, 5 e 8;
    - revisão final da branch (`opus`) e uma onda de correções de texto (M1 e M2).
  - **Despachos do orquestrador** (agente/modelo):
    - T1, T2 e T8: implementador `general-purpose`/sonnet;
    - T3, T4 e T7: implementador `model-engineer`/sonnet;
    - T5 e T6: implementador `geo-data`/sonnet;
    - um revisor `general-purpose`/sonnet por tarefa;
    - T6: um `web-fetch`/haiku, que não conseguiu ler os PDFs;
    - revisão final `general-purpose`/opus;
    - onda de correções: fixer e re-revisão `general-purpose`/sonnet.
  - **Commits** na `f0-ambiente`, de `86582ae` a `6b5935e` (9 commits, todos com `Co-Authored-By: Claude Sonnet 5.5`):
    - Tarefa 1: `CLAUDE.md`, `docs/PLANO_IMPLEMENTACAO.md` e `.claude/agents/model-engineer.md`;
    - Tarefa 2: esqueleto do repositório, `environment.yml`, `.gitignore`, `pyproject.toml` e env `rnap`;
    - Tarefa 3: `src/terrafm_temporal/utils.py`, `configs/model/terrafm.yaml` e `scripts/00_download_weights.py`;
    - Tarefa 4: `terrafm.py` e LICENSE do upstream (`e245c347`) em `encoders/third_party/`, e o wrapper `TerraFMEncoder`;
    - Tarefa 5: configs do mini-AOI e do BDC, e o teste com 1 janela real;
    - Tarefas 6 e 7: respostas da §9;
    - Tarefa 8: comandos no `CLAUDE.md`.
  - **Sessão principal, conferência final no HEAD `6b5935e`:**
    - `pytest tests -q -rs` deu `61 passed in 45.31s`, sem skip, nesta máquina (GTX 1650). O log está em `outputs/logs/f0_pytest_final.log`;
    - `git ls-files | grep -E "\.pth$|\.zarr|^data/|^outputs/"` não devolveu nenhuma linha;
    - os 6 itens da §9 têm "Resposta"; 9.4 e 9.6 são parciais.
  - Acrescentou esta entrada e as duas linhas da tabela-resumo.
- **Resultado:**
  - a F0 está implementada na branch `f0-ambiente`, ainda sem push e sem merge;
  - o `TerraFMEncoder` gera tokens 196×768 de uma janela real do BDC (item `S2-16D_V2_029030_20240625`);
  - os pesos estão em `data/weights/TerraFM-B.pth`, fora do git;
  - o ledger do orquestrador está em `.superpowers/sdd/2026-11-25-f0-ambiente/progress.md`, fora do git.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - **Fato errado ainda no `CLAUDE.md` e no PLANO (I1, revisão final):** as bandas estão "em uint16", mas os COGs do BDC estão gravados em int16, embora o STAC declare uint16. `PROVENANCE` é int16 com nodata −1. A correção não foi aplicada e espera a decisão do aluno. Enquanto isso, o teste da Tarefa 5 converte para uint16 depois de checar que não há negativos (R13).
  - **Comando de teste no `CLAUDE.md` (M6):** com dois `-m`, o pytest só usa o último. Para combinar os dois, o certo é `-m "not network and not gpu"`.
  - **Comparação fp16 × fp32:** o cosseno de 0,99999875 foi medido com DN sintéticos, não com dados reais. A comparação com dados reais fica para a F2.
  - **Testes:** rodaram só nesta máquina, não na RTX 2070.
  - **Desvio de TLS:** na Tarefa 6, o implementador `geo-data` tentou um `curl -k` ao SICAR, que desliga a verificação TLS. O classificador negou, e ele refez sem `-k`.
  - **`pypdf`:** na Tarefa 6, o `pypdf` foi instalado com `pip install --target` numa pasta temporária, fora do env `rnap` e do repositório (R11).
  - **Arquivos fora do lugar:** dois JSON do SNIRH foram gravados na raiz do repositório e retirados antes do commit.
  - **Leitura dos PDFs:** o `web-fetch`/haiku não leu os PDFs da Embrapa e do PCJ. O orquestrador conferiu o 1.196,7 ha e o "1200 ha" com um script stdlib no scratchpad.
  - **Decisões tomadas pela IA, e não pelo aluno** (rulings do ledger):
    - adiantar as Tarefas 6 e 7 para antes das 4 e 5 (R7);
    - gerar os briefs com awk, porque o `task-brief` da skill não reconhece títulos em português (R6);
    - converter int16 para uint16 em `_read_window` (R13);
    - usar `method="GET"` na busca STAC (R14);
    - não aplicar o I1 (R16);
    - manter o workspace `.superpowers/sdd/` (R15);
    - triagem dos itens estacionados da revisão final (R18).
  - **Ambiente:** o `conda init` continua pendente, e o `conda` não está no PATH dos shells.
  - **Registro principal:** o `claude/registro-uso-ia.md` do Projeto "TCC Jean" não foi atualizado, porque as ferramentas de Projects não estão disponíveis no Claude Code.

### [2026-11-25] Correção do dtype das bandas do BDC e do comando de teste
- **Etapa:** ambiente
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5`, sem subagentes.
- **Pedido do aluno:**
  - "push e o merge devem ser feitos apenas quando aprovados pelo usuário";
  - "a correção deve entrar nesta branch" (I1, da revisão final da F0);
  - "entre junto com a do item 2" (M6).
- **O que a IA fez:**
  - Conferiu o dtype no BDC antes de editar, com um script no scratchpad (`pystac-client` + `rasterio`, env `rnap`), sobre o item `S2-16D_V2_029030_20240625`:
    - B01, B04, B08 e B12 estão em `int16` no COG, com nodata 0;
    - o STAC declara `data_type: uint16` em `eo:bands`, com min 0 e max 10000;
    - `PROVENANCE` está em `int16`, com nodata −1; SCL, CLEAROB e TOTALOB estão em `uint8`.
  - Corrigiu o texto em três lugares:
    - `CLAUDE.md`, item "Bandas": int16 no COG, uint16 no STAC, converter para uint16 na leitura depois de checar negativos, e `PROVENANCE` em int16 com nodata −1;
    - `CLAUDE.md` e `docs/PLANO_IMPLEMENTACAO.md` §4.1: "o uint16 do BDC" virou "o DN do BDC";
    - `docs/PLANO_IMPLEMENTACAO.md` §3.2: as bandas estão "gravadas em int16 (o STAC declara uint16)".
  - Corrigiu o comando de teste no `CLAUDE.md`: para pular os testes de rede e os de GPU juntos, um só `-m "not network and not gpu"`.
  - Conferiu a correção com o pytest:
    - `-m "not network" -m "not gpu"` deu `58 passed, 3 deselected`, ou seja, só o último `-m` valeu;
    - `-m "not network and not gpu"` deu `55 passed, 6 deselected`;
    - 6 testes têm os marcadores `network` ou `gpu`.
  - Manteve como estavam a linha 79 do PLANO e o `geo-data.md`, que guardam `x` em uint16 no Zarr local. Os dois já seguem a regra de converter na leitura.
  - Não fez push nem merge.
- **Resultado:** um commit de documentação na branch `f0-ambiente`.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - O dtype foi conferido em um único item do BDC. Não foi verificado se todos os itens de 2017–2025 seguem o mesmo padrão.
  - "Sem negativos" vem do intervalo declarado no STAC (0 a 10000) e da checagem numa janela, no teste da Tarefa 5. Não foi conferido na imagem inteira.

### [2026-11-25] Push e merge da F0
- **Etapa:** ambiente
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5`, com a skill `superpowers:finishing-a-development-branch`.
- **Pedido do aluno:** "pode fazer o push e o merge".
- **O que a IA fez:**
  - Conferiu que `main` e `origin/main` estavam em `2736d86`, que é a base da `f0-ambiente`.
  - Rodou `git push -u origin f0-ambiente`.
  - Fez o merge da branch na `main` com `git merge --ff-only f0-ambiente`, em fast-forward e sem commit de merge.
  - Rodou a suíte completa na `main` depois do merge: `61 passed in 55.23s`, sem skip. O log está em `outputs/logs/f0_pytest_merged_main.log`.
  - Rodou `git push origin main` (`2736d86..ce08cd0`).
  - Não apagou a branch local `f0-ambiente` nem o workspace `.superpowers/sdd/2026-11-25-f0-ambiente/`.
- **Resultado:** `main`, `origin/main` e `origin/f0-ambiente` apontam para `ce08cd0`.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - Esta entrada foi escrita depois do push e ainda não foi commitada.
  - A entrada anterior diz "Não fez push nem merge", o que era verdade quando ela foi escrita.

### [2026-11-25] Plano da Fase F1 (Dados) com a skill writing-plans
- **Etapa:** dados
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5`, com a skill `superpowers:writing-plans` e 2 consultas à ferramenta `advisor`. Não usou subagentes.
- **Pedido do aluno:** "escreva o plano F1 com o writing-plans". Antes disso, na mesma sessão:
  - "pode apagar a branch local e o workspace. E liste os proximos passos";
  - colou a saída do `conda init`.
- **O que a IA fez:**
  - **Limpeza:** apagou a branch local `f0-ambiente`, já incluída na `main`, e o workspace `.superpowers/sdd/2026-11-25-f0-ambiente/`, depois de conferir que ele era ignorado pelo git.
  - **Leitura:** `docs/PLANO_IMPLEMENTACAO.md` (§0–§9), o plano da F0, os configs, o `utils.py`, os testes e o `.claude/agents/geo-data.md`.
  - **Checagens só de leitura**, com scripts no scratchpad e o env `rnap`:
    - **STAC do BDC:**
      - 23 composições por tile em 2024, a última de 18/12 a 31/12;
      - as origens dos COGs dos tiles 029029, 029030 e 030030 formam uma grade contínua de 10 m;
      - o WKT Albers não tem EPSG.
    - **`odc.stac.load` × leitura direta por janela:** os pixels são iguais, mas o `odc` devolve float32.
    - **Mini-AOI:** cai no recorte `r050c045`, dentro do tile 029030, a ~9 km das Posses.
    - **Disco:** 351 GB livres no D:.
    - **Serviços da ANA:** `portal1.snirh.gov.br/server/rest/services/consulta_geo/BHO_Trecho_Drenagem` tem polilinhas consultáveis em GeoJSON. Uma consulta na caixa das Posses devolveu 176 trechos, sem nenhum com o nome "Posses".
    - **Fontes de dados:**
      - o bucket do MapBiomas responde 403 (Coleções 10 e 11);
      - o MDE Copernicus GLO-30 no AWS responde 200, com 42695944 bytes.
    - **`earthengine-api`:** o código mostra que `ee.Initialize()` sem projeto usa o projeto gravado por `earthengine set_project`.
    - **D8:** uma implementação de referência (Priority-Flood+ε, D8, acumulação) confirmou as asserções do teste de duas bacias fixado no plano.
  - **Quatro perguntas ao aluno**, com as escolhas:
    - Posses pelo MDE;
    - APP pelo SICAR, com o plano B da drenagem da ANA;
    - conta GEE criada agora;
    - download do BDC nesta máquina.
  - **Plano:** criou `docs/superpowers/plans/2026-11-25-f1-dados.md`, com 10 tarefas e mais uma condicional (a 11).
  - **Ajustes depois da 2ª revisão do `advisor`:**
    - o cubo do mini-AOI vai para uma pasta separada (`data/cube_mini`); sem isso, o download de Extrema falharia no recorte `r050c045`;
    - o teste de D8 passou a usar duas bacias, porque o teste anterior contradizia a interface;
    - o P4 agora pede um ponto 200–300 m a montante da confluência, com ajuste de 60 m;
    - o GEE dispensa o `setx` e o reinício do VS Code;
    - os testes não usam mais scipy nem `affine`;
    - a tarefa condicional virou a Tarefa 11.
- **Resultado:** o plano da F1 está salvo e ainda não foi commitado nem aprovado.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - Um processo de checagem que leu COGs pela rede não terminou depois de imprimir tudo e foi parado. A causa não foi investigada; o plano manda acompanhar o download pela linha `DONE` do log.
  - A escala da drenagem da ANA não está nos metadados do serviço.
  - O tamanho do plano (~890 linhas) passa o da F0.
  - **Interpretações da IA, que o aluno aprova junto com o plano:**
    - um recorte que toca as Posses + 500 m vai inteiro para o teste;
    - blocos de validação de 2×2 recortes, com semente 2026;
    - as regras dos estratos;
    - completar os estratos com recortes de validação;
    - distância mínima de 60 m entre pontos;
    - silvicultura = classe 9 em ≥ 3 anos.

### [2026-11-25] Execução da F1 (Dados), Tarefas 1–4, pelo orchestrator
- **Etapa:** dados
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5` no agente `orchestrator`, com a skill `superpowers:subagent-driven-development` e 1 consulta à ferramenta `advisor`. Subagentes:
  - implementadores: `general-purpose` (Tarefa 1) e `geo-data` (Tarefas 2, 3, 4 e a rodada de correção da 4), todos com `sonnet`;
  - revisores por tarefa e a re-revisão da Tarefa 4: `general-purpose` com `sonnet`.
- **Pedido do aluno:** "execute o plano F1 com o orchestrator" (`docs/superpowers/plans/2026-11-25-f1-dados.md`).
- **O que a IA fez:**
  - criou a branch `f1-dados` e o ledger em `.superpowers/sdd/2026-11-25-f1-dados/progress.md` (fora do git);
  - Tarefa 1 (`ffad49f`): textos de 25/11 no PLANO (§3.2, §3.3, §3.5, §5), no `CLAUDE.md` e no `.claude/agents/geo-data.md`;
  - Tarefa 2 (`da080a2`): `configs/data.yaml` e `configs/aoi.yaml` (só acréscimos), `tiling.py` (grade `BDC_SM_V2`), `app.py` (`load_extrema`) e `tests/test_tiling.py`;
  - Tarefa 3 (`998340c`): `bdc.py` (busca STAC, mosaico por deslocamento de pixel, `to_dn_uint16`, máscara, doy, cubo Zarr retomável) e `tests/test_bdc.py`;
  - Tarefa 4 (`2952725`, `b29a339`): `scripts/01_download_bdc.py`, `tests/test_download_bdc.py` (com o marco C1) e o endurecimento do `create_cube` para criação interrompida;
  - baixou o mini-AOI de 2024 em segundo plano, com log em `outputs/logs/f1_bdc_mini_2024.log`.
- **Resultado:**
  - `EXTREMA_RECORTES=73` (saída do teste da Tarefa 2);
  - cubo do mini-AOI em `data/cube_mini/r050c045.zarr`: a última linha do log é `DONE n_dates=23 n_recortes=1`, das 15:29:02 às 15:37:24;
  - o teste do marco C1 (`test_c1_cube_recorte_to_tokens`) passou com os pesos reais, segundo o relatório do implementador;
  - suíte completa antes da rodada de correção, segundo o relatório: `93 passed`.
  - A execução parou na parada 5 (download de Extrema). O comando foi devolvido à sessão principal. As Tarefas 5–11 ficam para a retomada.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - Processos `python.exe` órfãos dos diagnósticos da Tarefa 2 continuaram abertos e não foram encerrados pela IA.
  - Abrir um COG e ler só o cabeçalho deixou o processo preso na saída (Windows, GDAL 3.12). A causa não foi investigada.
  - O tempo por data e a memória do download de Extrema não foram medidos; só o do mini-AOI (~20 s por data, 1 recorte).
  - Pré-requisitos do aluno ainda ausentes no início: GEE (P2), pacote do SICAR (P3) e exutório das Posses (P4).

### [2026-12-01] Retomada da F1: Tarefas 5–6 e correção de dtypes mistos no BDC
- **Etapa:** dados
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5` no agente `orchestrator`, com a skill `superpowers:subagent-driven-development`. Subagentes: implementadores `geo-data` com `sonnet` (Tarefas 5 e 6 e a correção de dtypes); revisores `general-purpose` com `sonnet`.
- **Pedido do aluno:** retomar o plano da F1 pela Tarefa 5, com o download de Extrema rodando em segundo plano pela sessão principal; depois, corrigir com prioridade a queda do download por dtypes mistos entre COGs, sem relançá-lo.
- **O que a IA fez:**
  - Tarefa 5 (`28de83d`): `watershed.py` (Priority-Flood+ε, D8, acumulação, exutório, área a montante), `assign_splits` em `tiling.py`, `load_posses` e `test_zone` em `app.py`, `scripts/03_app_layers.py --step posses`, `tests/test_watershed.py` e `tests/test_split.py`;
  - correção vinda da revisão da Tarefa 5 (`4917efe`): poligonização da máscara das Posses com conectividade 8;
  - Tarefa 6 (`e9caabd`): `load_sicar_app` em `app.py`, `--step app` e `tests/test_app.py`, com pacote do SICAR sintético;
  - correção prioritária (`4243abe`): `read_mosaic` aceita dtypes mistos quando a promoção é sem perda; `to_dn_uint16` aceita qualquer inteiro com checagem por valor; `doy_from_provenance` checa a faixa antes do cast; testes offline de retomada de cubo parcial e de dtypes mistos.
- **Resultado:**
  - suíte offline (`pytest tests -q -m "not network" -rs`), segundo o relatório do implementador da correção: `121 passed, 12 deselected, 1 warning in 54.08s`;
  - nenhuma camada real (Posses, APP) foi gerada: dependem do P4 e do P3;
  - o download de Extrema parou depois de 8 datas (2017-01-01 a 2017-04-23) e não foi relançado pela IA.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - O `--step posses` e o `--step app` só rodaram com dados sintéticos; os nomes reais do pacote do SICAR não foram conferidos.
  - Uma data em que o `PROVENANCE` de todos os tiles seja sem sinal ainda faz o download parar (falha alta, antes de gravar, retomável).
  - O aviso de depreciação do driver `Memory` do GDAL continua na suíte.
  - As Tarefas 7–11 ficaram para a próxima retomada.

### [2026-12-01] F1: Tarefa 7 e correção de COG do BDC sem georreferência
- **Etapa:** dados
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5` no agente `orchestrator`, com a skill `superpowers:subagent-driven-development`. Subagentes: implementadores `geo-data` com `sonnet` (Tarefa 7 e a correção); revisor `general-purpose` com `sonnet` (correção).
- **Pedido do aluno:** retomar a F1 pela Tarefa 7; depois, com prioridade, corrigir a nova queda do download de Extrema (COG `S2-16D_V2_029029_20170610_B03.tif` sem CRS). Política aprovada pelo aluno: um COG sem CRS e com o tamanho exato dos irmãos herda a georreferência de uma banda irmã do mesmo item, com uma linha `WARN nogeo <data> <href>` no log; qualquer outra divergência continua sendo erro.
- **O que a IA fez:**
  - Tarefa 7 (`8cf4d8a`): `mapbiomas.py` (`export_extrema` pelo GEE, `align_to_recorte` por vizinho mais próximo, `forest_target`, `write_labels`), `scripts/02_labels_mapbiomas.py` e `tests/test_mapbiomas.py`, só com dados sintéticos. A revisão dessa tarefa ficou pendente;
  - correção (`4adc8b7`): `read_mosaic` herda o CRS e o transform de um irmão quando o COG não tem CRS; o script imprime `WARN nogeo`; testes offline dos casos aceitos e de erro, e um de ponta a ponta que compara o cubo com e sem o COG quebrado.
- **Resultado:**
  - suíte offline, segundo o relatório do implementador: `137 passed, 12 deselected, 17 warnings in 50.29s`; 16 avisos são `NotGeoreferencedWarning` dos GeoTIFFs sintéticos sem CRS;
  - o download não foi relançado pela IA; o hash foi devolvido à sessão principal.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - A correção não foi testada contra um COG real; o implementador não conseguiu abrir o cabeçalho pela rede (o processo travou) e deixou um processo Python pendurado.
  - A Tarefa 7 ainda não foi revisada, e `export_extrema` nunca rodou contra o GEE.
  - O ajuste do SICAR em GPKG, a Tarefa 8 e a Tarefa 9 ficaram para a próxima retomada.

### [2026-12-01] F1: SICAR em GPKG, filtro de temas da APP e DN negativo no BDC
- **Etapa:** dados
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5` no agente `orchestrator`, com a skill `superpowers:subagent-driven-development`. Subagentes: implementadores `geo-data` com `sonnet`; revisores `general-purpose` com `sonnet` (Tarefa 7 e a correção do DN negativo).
- **Pedido do aluno:** revisar a Tarefa 7; ajustar a leitura do SICAR para GPKG com o filtro de temas decidido pelo aluno; e, com prioridade, corrigir a terceira queda do download de Extrema (DN −5 em 2017-09-30) com a política aprovada: DN entre −1000 e −1 vira 1 e o pixel continua válido; abaixo de −1000 a leitura falha; uma linha `WARN neg` no log.
- **O que a IA fez:**
  - revisão da Tarefa 7 (`8cf4d8a`), aprovada;
  - `de17255`: `load_sicar_app` lê GPKG (solto ou em zip), acha a camada de APP pelo nome do arquivo ou da camada, filtra `nom_tema` pelo texto configurado em `configs/data.yaml` (`app.sicar_tema_field`, `app.sicar_tema_contains`) e usa o CRS do arquivo; notas no PLANO §3.5 e no P3 do plano da F1;
  - `a1a1bc9`: filtro local dos `NotGeoreferencedWarning` dos testes sintéticos sem CRS;
  - `dd59776`: timeout no download do GEE e teste de registro 4326 → Albers;
  - `06f01e1`: `clip_small_negative_dn` em `bdc.py`, chave `bdc.neg_dn_clip_min: -1000`, `WARN neg` no script, testes offline e a frase da decisão no PLANO §3.2.
- **Resultado:**
  - suíte offline, segundo o relatório do implementador: `162 passed, 12 deselected, 1 warning in 76.45s`;
  - no arquivo real do SICAR, lido só em memória pelo implementador, o filtro deixa 2957 de 2975 feições, em 14 temas;
  - o download não foi relançado pela IA; o hash foi devolvido à sessão principal.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - O filtro "contém Área de Preservação Permanente" mantém 17 feições com nomes longos de topo de morro, declividade e vereda ("APP de Topos de Morro", "APP de Áreas com Declividades Superiores a 45 graus", "APP de Veredas", "APP a Recompor de Veredas"). O aluno precisa confirmar se elas entram.
  - O ajuste do GPKG ainda não foi revisado; as Tarefas 8 e 9 ficaram para a próxima retomada.

### [2026-12-01] F1: Tarefa 8 e rodadas reais da APP e do MapBiomas (Tarefa 9, Passos 2 e 3)
- **Etapa:** dados
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5` no agente `orchestrator`, com a skill `superpowers:subagent-driven-development`. Subagentes: implementadores `geo-data` com `sonnet` (correção do GPKG, Tarefa 8, Tarefa 9) e `general-purpose` com `sonnet` (esclarecimento de texto); revisores `general-purpose` com `sonnet`.
- **Pedido do aluno:** retomar pela revisão do ajuste do GPKG, fazer a Tarefa 8 e a Tarefa 9 até onde os pré-requisitos permitem (P2 e P3 resolvidos; P4 pendente). O aluno confirmou que o filtro de temas mantém os 14 temas com "Área de Preservação Permanente", inclusive as APPs de topo de morro, declividade e veredas.
- **O que a IA fez:**
  - a revisão do ajuste do GPKG achou um erro que derrubaria a rodada real (`make_valid` levantava `GEOSException` numa feição inválida do arquivo do SICAR); correção em `d4e5460` (`make_valid(method="structure")`, só partes poligonais) com teste de regressão;
  - Tarefa 8 (`57cb707`): `reference.py` (estratos de trajetória, sorteio estratificado com distância mínima, tabela e CSV que recusa sobrescrever) e `scripts/03b_reference_points.py`, só com testes sintéticos;
  - Tarefa 9, Passos 2 e 3: `scripts/03_app_layers.py --step app` (log `outputs/logs/f1_app.log`) e `scripts/02_labels_mapbiomas.py` (log `outputs/logs/f1_mapbiomas.log`); `tests/test_f1_real.py` (`89d1c24`);
  - `5cb6e74`: esclarecimento do escopo do filtro de temas em `configs/data.yaml` e no PLANO §3.5.
- **Resultado:**
  - `APP area_ha=1527.0 source=sicar` (em `outputs/logs/f1_app.log`); camada em `data/vector/app.gpkg`;
  - `LABELS n_recortes=73 years=2017-2025` (em `outputs/logs/f1_mapbiomas.log`); rótulos em `data/labels/mapbiomas_c11/`, exportação em `data/raw/mapbiomas/extrema_c11_2017_2025.tif` (291 024 bytes);
  - suíte offline (`pytest tests -q -m "not network" -rs`), rodada pelo orquestrador: `186 passed, 2 skipped, 13 deselected, 1 warning in 57.34s`; os 2 skips são os testes da zona de teste, que esperam o P4.
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - A delimitação das Posses, a divisão espacial e o sorteio dos pontos não rodaram: dependem do exutório (P4).
  - O CSV de pontos sai com os ids agrupados por estrato e com a coluna `estrato` visível, o que pode enviesar a interpretação.
  - O download de Extrema seguiu em segundo plano, fora do controle da IA; o log mostra linhas `WARN neg` (DN −5 e −4 recortados para 1).

### [2026-12-02] F1: Posses, pontos de referência, fechamento e revisão final da branch
- **Etapa:** dados
- **Ferramenta:** Claude Code (VS Code), modelo `claude-opus-5-5` no agente `orchestrator`, com a skill `superpowers:subagent-driven-development`. Subagentes: `geo-data` com `sonnet` (Tarefa 9, Passos 1 e 4); `general-purpose` com `sonnet` (Tarefa 10, onda de correção final e revisões por tarefa); `general-purpose` com `opus` (revisão final da branch).
- **Pedido do aluno:** fechar a F1 depois do P4: rodar as Posses e a divisão com o exutório escolhido em 2026-12-02, sortear os pontos de referência, fazer o fechamento (Tarefa 10), a revisão final e os commits; o push e o PR ficam com a sessão principal.
- **O que a IA fez:**
  - registrou o histórico do P4 (1º ponto falhou com 0,6 ha; exutório final no canal das Posses do MDE, escolhido pelo aluno) no PLANO §3.5 (`3812770`) e commitou o exutório (`a264660`);
  - rodou `scripts/03_app_layers.py --step posses` e `scripts/03b_reference_points.py` (logs `outputs/logs/f1_posses.log` e `outputs/logs/f1_reference.log`; o log da tentativa falha ficou em `outputs/logs/f1_posses_run1_point1_failed.log`);
  - Tarefa 10 (`7d48d10`): respostas da §9 (itens 4 e 6) e comandos da F1 no `CLAUDE.md`;
  - revisão final da branch (opus): pronta para merge, sem achados críticos; onda de correção (`340d475`): o aceite das Posses passa a rodar sem rede, e a citação dos 73 recortes aponta para `outputs/logs/f1_mapbiomas.log`;
  - conferiu o cubo de Extrema completo com um script só de leitura.
- **Resultado:**
  - `POSSES area_ha=1200.0 bbox=-46.26349,-22.89441,-46.22320,-22.83204` e `SPLIT train=46 val=15 test=12` (`outputs/logs/f1_posses.log`); o aceite contra a Embrapa passou;
  - `GOLD floresta_estavel=40+0`, `nao_floresta_estavel=40+0`, `ganho=60+0`, `perda=10+10`, `silvicultura=20+0`, `app_aleatorio=20+0` (`outputs/logs/f1_reference.log`); `data/gold/pontos_referencia.csv` com 200 linhas e `y2017..y2025` vazios;
  - cubo: 73 recortes, `x` (207, 12, 224, 224) uint16, `done` verdadeiro em 15111 de 15111; o log do download fecha com `DONE n_dates=207 n_recortes=73`;
  - suíte completa, com rede: `201 passed, 1 warning in 107.22s`, sem skip (`outputs/logs/f1_pytest_final_fullcube.log`).
- **Verificação humana:** a preencher pelo aluno
- **Limitações/erros:**
  - O exutório final não foi confirmado de forma independente; o aceite contra a Embrapa (área +0,27%, caixa até 0,004°) é a evidência.
  - No CSV de referência, os ids saem agrupados por estrato e a coluna `estrato` fica visível, o que pode enviesar a interpretação; o arquivo está em UTF-8 sem BOM, o que pode quebrar os acentos no Excel.
  - O log do download tem 50 linhas `WARN neg` (DN negativo recortado para 1); a F2 deve contar esses pixels por data.
  - A execução anterior parou no limite de uso da API e foi retomada pelo ledger.

### [2026-12-02] Sessão principal da F1: download, P2–P4, PR e plano da F2
- Etapa: dados
- Ferramenta: Claude Code (VS Code), modelos claude-opus-5-5, claude-sonnet-5-5 e claude-haiku-4-5-20251001 (o aluno trocou o modelo durante a sessão)
- Pedido do aluno: executar o plano F1 com o orchestrator; ajudar com P2 (GEE), P3 (SICAR) e P4 (exutório das Posses); conduzir o download de Extrema; desativar a suspensão do PC; verificar, commitar e abrir o PR da F1; atualizar o CLAUDE.md e o PLANO; gerar a cópia cega dos pontos de referência; montar o plano da F2.
- O que a IA fez:
  - despachou e retomou o agente `orchestrator` (detalhes nas entradas da F1) e repassou a ele as decisões do aluno;
  - rodou o download do BDC de Extrema em segundo plano (5 quedas: dtype misto, COG sem CRS, DN negativo, pausa pedida pelo aluno, erro de leitura de rede); preservou cada log em `outputs/logs/f1_bdc_extrema_run*.log` e relançou com a retomada por data;
  - P2: diagnosticou o bloqueio do OAuth do Google (login via `gcloud`) e orientou `earthengine authenticate --auth_mode=localhost`;
  - P3: inspecionou `data/raw/sicar/MG_Extrema_APP.gpkg` (camadas, temas, CRS) e levou ao aluno a escolha dos temas de APP;
  - P4: propôs pontos a partir da drenagem da ANA (`BHO_Trecho_Drenagem`) e da APP do SICAR; quando o 1º ponto do aluno falhou no aceite (0,6 ha), traçou o fluxo D8 no MDE e testou 4 exutórios com `app.load_posses`; o aluno escolheu (−46,23197; −22,83386);
  - desativou a suspensão e a hibernação por inatividade (`powercfg`), a pedido do aluno;
  - verificou a branch (`201 passed`, sem dados no diff), fez o push de `f1-dados` e abriu o PR #1; o merge foi feito pelo aluno;
  - commit `64bb0e8`: Fatos do BDC no `CLAUDE.md` e 73 recortes no PLANO §3.6;
  - gerou `data/gold/pontos_referencia_cego.csv` (ids `B001…B200` embaralhados com semente 2026, sem `estrato` nem `obs`, UTF-8 com BOM) e `data/gold/mapa_ids_cego.csv`;
  - escreveu `docs/superpowers/plans/2026-12-02-f2-embeddings.md` e criou a branch `f2-embeddings` a partir da `main`.
- Resultado: F1 na `main` (merge do PR #1, `9c905e7`); cubo de Extrema completo (`DONE n_dates=207 n_recortes=73`); plano da F2 pronto para revisão do aluno.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - O script que gerou a cópia cega ficou fora do repositório; o mapa de ids permite reproduzir o resultado.
  - A configuração de "fechar a tampa" do `powercfg` não pôde ser conferida.
  - Os 200 pontos de referência continuam sem interpretação; o aluno adiou a decisão sobre quem interpreta.
  - O relatório do orquestrador citou 50 avisos `WARN neg`; somando todos os logs, são 61 ocorrências distintas.

### [2026-12-02] F2 Embeddings: tokens do TerraFM-B, dataset e sondagem de sanidade
- Etapa: modelo
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (orquestrador) com subagentes Claude Sonnet 5.5 (model-engineer, revisores, results-auditor); um subagente de correção de documentação rodou em Claude Haiku 5.5 (commit 59bade3) e a revisão final da branch, em Claude Opus (opus)
- Pedido do aluno: executar o plano da F2 (`docs/superpowers/plans/2026-12-02-f2-embeddings.md`): extrair os tokens de patch do TerraFM-B congelado para todas as datas do cubo de Extrema, montar o dataset de tokens e passar a sondagem linear de sanidade (§4.7); a extração completa rodou nesta máquina (GTX 1650), por decisão do aluno (P3).
- O que a IA fez:
  - Tarefas 1 a 6, commits `9975d29`, `7ee2205`, `8daf1a2`, `807050e`, `b1e39b6` e o de fechamento;
  - criou `src/terrafm_temporal/data/tokens.py`, `src/terrafm_temporal/data/dataset.py`, `src/terrafm_temporal/probe.py`, `scripts/04_extract_tokens.py`, `scripts/05_sanity_probe.py`, `configs/probe.yaml` e os testes `tests/test_tokens.py`, `tests/test_extract_tokens.py`, `tests/test_dataset.py`, `tests/test_probe.py` e `tests/test_f2_real.py`; alterou `configs/data.yaml` e `src/terrafm_temporal/utils.py`;
  - rodou a extração do mini (23 datas), a extração da data da sondagem (2024-07-27) e a sondagem; a extração completa foi rodada pela sessão principal;
  - no fechamento, acrescentou três testes de aceite (armazéns completos, dataset por split, rodada da sondagem) e trocou a estimativa de tamanho do PLANO §3.6 pelo valor medido.
- Resultado:
  - mini: `RECORTE r050c045 written=23 s=6.8`;
  - extração completa: `DONE n_recortes=73 n_dates=207` em `outputs/logs/f2_tokens_extrema.log`;
  - sondagem: `PROBE date=2024-07-27 n_train=8947 n_val=2932 bal_acc_val=0.9112 passed=True run=...\outputs\runs\20261202-1351_sanity_probe` (`outputs/logs/f2_sanity_probe.log`);
  - tamanho de `data/tokens/`: `4.0G` (`du -sh`), `4188735079` bytes (`du -sb`);
  - suíte completa: `240 passed, 1 warning in 163.84s (0:02:43)` (`outputs/logs/f2_pytest_final.log`), sem falha nem skip;
  - o aviso é `RuntimeWarning: DeprecationWarning: 'Memory' driver is deprecated since GDAL 3.11` em `tests/test_watershed.py::test_load_posses_on_synthetic_dem`, vindo de `rasterio/features.py:129` (biblioteca, não do código do projeto).
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - A primeira tentativa da extração completa travou sem erro, no recorte r044c048 (por volta da data de índice 181), depois de `RECORTE r044c047 written=206 s=93.3`. A causa não foi identificada (sem suspensão nem erro de GPU no log do sistema). A sessão principal percebeu a trava às 14:04:57 (horário que ela informou); a última escrita em `outputs/logs/f2_tokens_extrema_try1_hang.log` foi às 14:03:32 (mtime do arquivo, `stat`). O processo foi encerrado e a extração relançada, com retomada; o log da tentativa está em `outputs/logs/f2_tokens_extrema_try1_hang.log`. Por isso o log final (`outputs/logs/f2_tokens_extrema.log`) tem 71 linhas `RECORTE ... written=206`, uma `RECORTE r044c048 written=26 s=7.3` (a retomada do recorte interrompido) e `SKIP r044c047`.
  - No mini, a similaridade de cosseno entre fp16 e fp32 foi conferida só contra o limiar de 0,99; o valor não foi impresso.
  - A regra de corte do §7 não foi aplicada, por decisão do aluno.

### [2026-12-02] Sessão principal da F2: orquestração, extração completa e PR
- Etapa: modelo
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: executar o plano da F2 com o agente orchestrator, rodar a extração completa na sessão principal, verificar suíte e diff, fazer o push da branch `f2-embeddings` e abrir o PR para a main, sem merge.
- O que a IA fez:
  - commit `f7febe1` com o plano da F2 e a entrada anterior do registro;
  - perguntou ao aluno os dois pontos que vieram em aberto: P3 (decidido depois do mini: rodar nesta máquina, GTX 1650) e a regra de corte do §7 (não aplicar; o PLANO §7 não mudou);
  - despachou o orchestrator (Tasks 1–5), rodou em segundo plano a extração completa `scripts/04_extract_tokens.py --aoi extrema` com log em `outputs/logs/f2_tokens_extrema.log` e acompanhou pelo log; retomou o orchestrator para a Task 6 e a revisão final;
  - rodou a suíte completa (`outputs/logs/f2_pytest_main_session.log`), conferiu o diff `main..f2-embeddings`, fez o push e abriu o PR.
- Resultado:
  - extração: `DONE n_recortes=73 n_dates=207`;
  - suíte: `240 passed, 1 warning in 169.61s (0:02:49)`, sem falha nem skip;
  - `git diff --name-only main..HEAD` sem nenhum arquivo de `data/`, `outputs/`, `*.zarr` ou `*.pth`.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - A primeira tentativa da extração travou sem erro (processo vivo, tempo de CPU parado, GPU sem erro no log do sistema); a causa não foi identificada. Correção de horário da entrada anterior: 14:04:57 é o mtime da última gravação no armazém (`data/tokens/r044c048.zarr/tokens/c/181/0/0`), não o momento em que a trava foi percebida; a sessão principal só a notou por volta de 14:32, quando o monitor expirou sem eventos, e então encerrou o processo, guardou o log como `outputs/logs/f2_tokens_extrema_try1_hang.log` e relançou com retomada.
  - O monitor da primeira tentativa só procurava erros e `DONE`, por isso a trava ficou cerca de 27 min sem ser percebida; na segunda tentativa havia um alarme de inatividade.

### [2026-12-02] Merge da F2 e plano da F3
- Etapa: modelo
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: fazer o merge do PR #2 (F2) e escrever o plano da F3 (modelos P e B3).
- O que a IA fez:
  - merge do PR #2 na main (merge commit `c0ec0a2`, mesmo estilo do PR #1), com `--match-head-commit`; main local atualizada; branch `f2-embeddings` mantida;
  - leu o PLANO (§3.4, §4.2–§4.5, §5–§7, §9.5), o plano da F2, `data/dataset.py`, `configs/data.yaml`, `utils.py`, `mapbiomas.forest_target`, o CSV de referência e o código do `mambapy` 1.2.0 instalado;
  - perguntou ao aluno: avaliação da F3 (MapBiomas agora; código dos pontos de referência pronto para rodar depois) e máquina dos treinos (decidir depois de medir a época no mini);
  - escreveu `docs/superpowers/plans/2026-12-02-f3-modelos.md` (8 tarefas, sem commit).
- Resultado: plano da F3 aguardando a revisão do aluno; a execução vai ser feita numa nova conversa.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - Os hiperparâmetros do plano (d, d_state, lr, épocas, paciência, decodificador) são escolhas da IA ancoradas no PLANO e no MambaSL, não validadas em dados; o aluno os aprova junto com o plano.
  - Fato verificado no código instalado: o `mambapy` 1.2.0 não tem opção para remover o termo D (`MambaBlock.D` é sempre `nn.Parameter`); o plano o troca por um buffer de zeros.
  - O "referência concluída" do C3 continua pendente, porque os 200 pontos ainda não foram interpretados.

### [2026-12-03] Execução da F3: modelos P e B3, treino e avaliação
- Etapa: modelo
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (orquestrador, com consultas ao advisor); subagentes: model-engineer (sonnet; opus na implementação da T2), revisores general-purpose (sonnet), results-auditor (sonnet) e revisão final general-purpose (opus)
- Pedido do aluno: executar o plano da F3 (`docs/superpowers/plans/2026-12-02-f3-modelos.md`): implementar P (Mamba temporal) e B3 (média anual), treinar os dois na área toda nesta máquina (GTX 1650), avaliar em `val` e `test` contra o MapBiomas e registrar as decisões no PLANO.
- O que a IA fez:
  - T1: model-engineer sonnet (implementação e correção); T2: model-engineer opus (implementação) e sonnet (correção); T3 a T7: model-engineer sonnet; T8: model-engineer sonnet, results-auditor sonnet e revisão final opus; revisores general-purpose sonnet em T1 a T7;
  - a sessão principal rodou `scripts/05b_annual_features.py --aoi extrema` (`DONE n_recortes=73 n_years=9`) e os treinos completos de P e B3 (`outputs/runs/20261202-2353_p_mamba` e `outputs/runs/20261203-0053_b3`);
  - correções vindas da revisão: NDVI/NBR por data (T1); testes do alcance entre anos e de lote (T2); tabela rastreável ao eval json e ids do split (T6); predição em fp32 com erro em logit não finito (commit `e35d3a6`);
  - T8: reavaliou as duas rodadas em `val` e `test`, acrescentou `test_runs_have_required_files` e `test_table_matches_eval_files` e registrou as decisões no §4.2 e no §4.5 do PLANO.
- Resultado:
  - teste, pixels do MapBiomas (`outputs/tables/f3_p_vs_b3.md`): p_mamba bal_acc 0.8787, f1_forest 0.7657; b3 bal_acc 0.8902, f1_forest 0.7994; n = 5419008 nos dois;
  - validação (`outputs/tables/f3_p_vs_b3_val.md`): p_mamba bal_acc 0.9044, f1_forest 0.8716; b3 bal_acc 0.9164, f1_forest 0.8899; n = 6756462;
  - nesta rodada, B3 ficou acima de P nas duas métricas, nos dois conjuntos (uma semente);
  - o bal_acc de `eval_val.json` coincide com o `val_bal_acc` de `metrics.json` nas duas rodadas;
  - suíte: `314 passed, 1 warning` (`outputs/logs/f3_pytest_final.log`), sem falha nem skip.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - R7: a Conv1d de entrada de P (kernel 5, não causal), aplicada à série compactada, deixa os 2 últimos passos válidos de um ano verem até 2 passos válidos do ano seguinte; o aluno aceitou em 2026-12-03 e o teste `test_mamba_head_cross_year_reach_is_bounded` limita o alcance;
  - R9: a primeira avaliação do teste foi descartada, porque `predict_split` usava autocast fp16 e os logits saíam NaN em Extrema; foi corrigido no commit `e35d3a6` (predição em fp32, erro em logit não finito) e a avaliação foi refeita, sobrescrevendo as saídas antigas;
  - os pontos de referência ainda não foram interpretados (`gold=not_interpreted`), então o "referência concluída" do C3 continua pendente e as métricas por pixel são contra o MapBiomas, o rótulo fraco, e não contra a referência;
  - uma semente apenas (2026); as 3 sementes do §4.5 ficam para a F5;
  - os hiperparâmetros são escolhas da IA ancoradas no PLANO e no MambaSL, não varridas.

### [2026-12-03] Condução da F3 pela sessão principal e fechamento da branch
- Etapa: experimentos
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (sessão principal, que despachou o agente orchestrator)
- Pedido do aluno: executar o plano da F3 com o orchestrator, rodar na sessão principal os comandos longos (atributos anuais de Extrema e treinos completos), trazer os tempos do mini para a escolha da máquina, verificar a branch, fazer o push e abrir o PR sem merge.
- O que a IA fez:
  - criou a branch `f3-modelos` a partir da main (`c0ec0a2`) e fez o commit `2230daf` com o plano e a entrada anterior do registro;
  - despachou o orchestrator e o retomou depois de cada parada (Task 1 Passo 7, Task 7 Passo 6 e Task 8);
  - rodou em segundo plano `scripts/05b_annual_features.py --aoi extrema` (`outputs/logs/f3_annual_extrema.log`, termina com `DONE n_recortes=73 n_years=9`), com um monitor de erro, DONE e 10 min sem linha nova;
  - perguntou ao aluno a máquina e o R7; o aluno escolheu esta máquina (GTX 1650) e aceitou o R7;
  - rodou em cadeia os treinos de P e B3 a partir de `16fc56b` com a árvore limpa (`outputs/logs/f3_train_p.log` e `outputs/logs/f3_train_b3.log`, os dois terminam em `DONE`);
  - conferiu que o diff main..f3-modelos não tem arquivos de data/, outputs/, *.zarr ou *.pth e rodou a suíte completa.
- Resultado:
  - a rodada de correções da revisão final (`704f934`) refez as avaliações; a tabela `outputs/tables/f3_p_vs_b3.md` traz os mesmos valores citados na entrada anterior;
  - suíte completa rodada pela sessão principal em `704f934`: `316 passed, 1 warning in 170.27s`, sem falha nem skip (saída do terminal); `outputs/logs/f3_pytest_final.log` registra `316 passed, 1 warning in 171.89s`. Isso substitui o `314 passed` da entrada anterior, cujo log foi sobrescrito pela rodada de correções.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - o R9 (predição em fp32 depois dos logits NaN com autocast fp16) foi decidido pelo orchestrator como correção de bug e está no PLANO §4.2; falta o aceite explícito do aluno;
  - o tempo e a memória de Extrema na GTX 1650 não foram medidos antes do treino; a máquina foi escolhida pelo aluno sem esse número.

### [2026-12-03] F4: baselines B1, B2, Ref e ablação A2 (P-LTAE) executadas pelo orchestrator
- Etapa: modelo / experimentos
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (orchestrator), com implementadores model-engineer/sonnet e revisores general-purpose/sonnet
- Pedido do aluno: executar o plano da F4 na branch `f4-baselines`: baselines B1 (limiar de NDVI/NBR), B2 (TempCNN por pixel) e Ref (MapBiomas), mais a A2 (P-LTAE, leitura (a) de P4), e comparar tudo com P e B3 da F3 numa tabela única.
- O que a IA fez:
  - implementou a cabeça L-TAE com softmax mascarado, a TempCNN, as amostras por pixel de B2, o ajuste de limiar de B1 e a rodada Ref, com testes e commits na branch `f4-baselines`;
  - rodou treinos de fumaça no mini-AOI; os treinos completos de P-LTAE e B2, B1 e Ref rodaram em `outputs/runs/20261203-1159_p_ltae`, `20261203-1249_b2`, `20261203-1307_b1` e `20261203-1307_ref_mapbiomas`, todos a partir de `b3de8aa` com `git_dirty: false`;
  - avaliou `val` e `test` com `scripts/07_evaluate.py`, usando `--from-eval` para P e B3, e gerou `outputs/tables/f4_test.md` e `outputs/tables/f4_val.md` (logs em `outputs/logs/f4_eval_test.log` e `f4_eval_val.log`);
  - acrescentou os testes `test_f4_runs_have_required_files` e `test_f4_table_matches_eval_files`, e as decisões da F4 ao §4.4 e §4.6 do PLANO.
- Resultado: as tabelas e as métricas estão nos arquivos acima; a suíte completa registrou `359 passed, 1 warning in 304.56s (0:05:04)` em `outputs/logs/f4_pytest_final.log`. Os `eval_*.json` de P e B3 da F3 não mudaram (mtimes iguais antes e depois da avaliação).
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - os pontos de referência ainda não estão interpretados (`y2017..y2025` vazios em `data/gold/pontos_referencia.csv`), então as colunas `ref_*` da tabela saem "—" e a reavaliação com `--gold` fica pendente;
  - uma semente apenas (2026); sementes extras, A1 e A3 ficam para a F5;
  - na Ref, o rótulo −1 vira 0 (contagem em `outputs/runs/20261203-1307_ref_mapbiomas/metrics.json`);
  - hiperparâmetros são escolhas do plano, não varridas.

### [2026-12-03] Sessão principal: R9, ferramentas da referência (C3), plano e condução da F4
- Etapa: dados | modelo | experimentos
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (sessão principal; despachou o agente orchestrator e um agente web-fetch)
- Pedido do aluno: registrar o aceite do R9; explicar fp16 × fp32 e por que B3 ficou acima de P; preparar o marco C3 (o aluno interpreta os pontos); preencher B001–B010 "como referência" (recusado, ver abaixo; trocado por exemplo e fichas); planejar e executar a F4 com o orchestrator.
- O que a IA fez:
  - commit `eb18ff3` (aceite do R9 no PLANO §4.2) e atualização da descrição do PR #3; o merge do PR #3 foi feito pelo aluno;
  - branch `c3-referencia` (sem push): `scripts/03c_reference_blind.py` (KML, conferência e junção da cópia cega; commit `f1d94e8`) e `scripts/03d_reference_chips.py` (fichas RGB anuais; commit `d82f6d6`), com testes; gerou `data/gold/pontos_referencia_cego.kml` e as fichas de B001–B010 em `outputs/gold_fichas/`; criou `docs/exemplo_pontos_referencia_cego.csv` com linhas fictícias;
  - não preencheu B001–B010: rótulos da IA (sem acesso ao histórico do Google Earth) ou copiados do MapBiomas/modelo contaminariam a referência;
  - consultou, por um agente web-fetch, o código do L-TAE (MIT), do PANGAEA, do BreizhCrops e do temporalCNN (GPL-3.0) e escreveu `docs/superpowers/plans/2026-12-03-f4-baselines.md` (commit `fa7f5e9`, branch `f4-baselines`); o aluno escolheu a leitura (a) da A2 e tirou a `c3-referencia` dos pré-requisitos;
  - rodou em segundo plano `scripts/05c_pixel_samples.py --aoi extrema` (`DONE split=train n_pixels=94208`, `DONE split=val n_pixels=15360`) e, em cadeia a partir de `b3de8aa`, as rodadas completas de P-LTAE, B2, B1 e Ref (`outputs/logs/f4_train_{p_ltae,b2,b1,ref}.log`, todas com `DONE`).
- Resultado: F4 executada até a Task 7, Passo 9 (commit `f07d27f`); faltam a revisão da T7, o results-auditor, a revisão final da branch e a proposta de PR (passo de retomada no ledger `.superpowers/sdd/2026-12-03-f4-baselines/progress.md`).
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - a suíte completa da `c3-referencia` falhou em 4 testes de rede por HTTP 500 do BDC (sem rede: 323 passed); a branch ainda não tem PR;
  - as colunas de referência da tabela da F4 estão "—" até o CSV cego ser interpretado e juntado (`--step merge`), seguido de `07_evaluate.py --gold`;
  - as estimativas de tempo dadas ao aluno durante os treinos foram aproximações a partir dos tempos por época dos logs, não resultados.

### [2026-12-03] F4: reavaliação de árvore limpa e fechamento da branch
- Etapa: experimentos
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (sessão principal)
- Pedido do aluno: retomar a F4 depois da pausa; escolheu reavaliar as rodadas da F4 a partir de uma árvore limpa e autorizou o push da `f4-baselines` e o PR (sem merge).
- O que a IA fez:
  - retomou o orchestrator, que concluiu a revisão da Task 7, a auditoria (results-auditor) e a revisão final da branch (opus);
  - o orchestrator apontou que as avaliações da F4 da entrada anterior (`f07d27f`) gravaram `git_dirty: true`, porque `tests/test_f4_real.py` e docs estavam sem commit durante a avaliação (nenhum arquivo de `src/`, `scripts/` ou `configs/` mudou entre `b3de8aa` e `f07d27f`). A frase "todos a partir de `b3de8aa` com `git_dirty: false`" daquela entrada vale para os treinos, não para as avaliações;
  - preservou os logs e as tabelas anteriores como `outputs/logs/f4_eval_{test,val}_dirty.log` e `outputs/tables/f4_{test,val}_dirty.md`;
  - reavaliou, a partir de `46623ea` com a árvore limpa, P-LTAE, B2, B1 e Ref em `test` e `val` (`--run`); P e B3 da F3 entraram com `--from-eval` (logs `outputs/logs/f4_eval_{test,val}.log`, ambos com `DONE`).
- Resultado:
  - os 8 `eval_*.json` das rodadas da F4 gravam `git_commit` `46623ea` e `git_dirty: false`; os de P e B3 continuam em `704f934`;
  - `outputs/tables/f4_test.md` e `f4_val.md` ficaram idênticas às anteriores (`diff` sem diferença).
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - as colunas de referência continuam "—" até o CSV cego ser interpretado e juntado; depois, `07_evaluate.py --gold` com `--from-eval` em todas as rodadas;
  - o `eval_*.json` da Ref grava bal_acc = f1 = 1,0 por construção (rótulo contra ele mesmo); a tabela mostra "—", e esses valores não devem ser citados.

### [2026-12-04] Segunda máquina ativa: RTX 5050 em WSL2 com torch cu130
- Etapa: ambiente
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: continuar o desenvolvimento numa nova máquina (RTX 5050 de 8 GB) mantendo a máquina da GTX 1650 também ativa; cada tabela declara a máquina; registrar a GPU e a build do torch em cada rodada; copiar `data/` e `outputs/runs/` em vez de recalcular.
- O que a IA fez:
  - diagnosticou que, nesta máquina, o Windows nativo não serve (o Smart App Control bloqueia o `python.exe` do conda-forge, código 0xC0E90002) e que a build `torch 2.14.1+cu126` não roda na RTX 5050 (sm_120, "no kernel image");
  - no WSL2 (Ubuntu 24.04), instalou o Miniconda, deixou só o canal conda-forge e criou o env `rnap` a partir do novo `environment-cu130.yml` (`torch 2.14.1+cu130`, `TORCH_DISABLE_NATIVE_JIT=1` no próprio env, porque sem compilador C os kernels Triton do PyTorch falham no backward);
  - registrou a decisão na §0 e na §2 de `docs/PLANO_IMPLEMENTACAO.md` e atualizou a seção Ambiente do `CLAUDE.md`, com as duas máquinas ativas e as regras de convivência;
  - `tests/test_environment.py` passou a aceitar as builds `cu126` e `cu130` e a conferir a arquitetura da GPU instalada;
  - `utils.env_info()` grava `torch_version`, `gpu` e `os` no `config.yaml` de cada rodada (`make_run_dir`), com teste em `tests/test_probe.py` (escrito antes, visto falhar e depois passar).
- Resultado: no WSL, `pytest -m "not network"` passa em tudo fora dos arquivos `*_real` (320 passaram, 10 pulados); as 16 falhas restantes estão todas em `*_real` e vêm da falta de `data/` e `outputs/runs/` nesta máquina.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - os testes no WSL rodaram sobre a árvore do Windows (`/mnt/c`, `PYTHONPATH=src`), sem o pacote editável; falta rodar a suíte no clone do GitHub dentro do WSL, com os dados copiados;
  - falta rodar a suíte na GTX 1650 depois do merge, para confirmar a `cu126`;
  - as rodadas de F3 e F4 já feitas não têm `torch_version`, `gpu` e `os` no `config.yaml` (todas vieram da GTX 1650 com `cu126`);
  - o `TORCH_DISABLE_NATIVE_JIT=1` muda quais kernels rodam no Linux; o efeito disso nos números não foi medido.

### [2026-12-04] RTX 5050: dados recalculados, download paralelo do BDC e F2–F4 refeitas
- Etapa: dados
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: recalcular `data/` na RTX 5050 em vez de copiar (SICAR baixado de novo do CAR; pontos de referência fora até nova decisão); usar Miniforge no lugar do Miniconda; acrescentar a coluna da máquina nas tabelas; acelerar o download do BDC (8 e depois 15 conexões); rodar F3 e F4 nesta máquina.
- O que a IA fez:
  - clonou o repositório do GitHub em `~/RNAP_UnB2026` (WSL); registrou no PLANO §0 e no CLAUDE.md que cada máquina calcula o seu `data/` e que o `03b` não roda aqui (`863b6e2`);
  - instalou o gcloud em `~/google-cloud-sdk` para a autenticação do GEE (o cliente padrão do `earthengine authenticate` foi bloqueado pelo Google); o aluno autenticou;
  - trocou o Miniconda pelo Miniforge no WSL (env `rnap` recriado do `environment-cu130.yml`; versões iguais, salvo patches de bibliotecas de rede e autenticação) e desinstalou o Miniconda do Windows;
  - `07_evaluate.py` ganhou a coluna `maquina` (`gpu` do `config.yaml`); `test_f3_real` passou a ler as 5 primeiras células, porque a tabela da F3 ganhou as colunas `ref_*` depois desse teste (`fb0e98c`);
  - mediu a vazão do servidor do BDC (~0,5 MB/s por conexão; ~1,9 MB/s somados com 4) e fez o `01_download_bdc.py` ler as 15 camadas de cada data em paralelo, cada thread com o seu `rasterio.Env` (`5a7a993`, `bdc.read_workers: 8`; `f6ee159`, 15); o cubo do mini rebaixado em paralelo saiu idêntico ao sequencial;
  - rodou, nesta ordem: pesos do TerraFM, BDC do mini, `--step posses`, MapBiomas (GEE), `--step app`, BDC de Extrema, tokens, sondagem de sanidade, séries anuais, amostras por pixel, treinos de P, B3, P-LTAE, B2, B1 e Ref, avaliações e a suíte completa (logs em `outputs/logs/`, fila em `outputs/logs/pipeline_extrema.log`).
- Resultado:
  - `--step posses`: 1200 ha, divisão 46/15/12; `--step app`: `APP area_ha=1527.0`; MapBiomas: 73 recortes, 2017–2025;
  - BDC de Extrema: 207 datas × 73 recortes; 62 avisos distintos (1 `WARN nogeo`, 61 `WARN neg`, mínimo −670), em 4 partes de log (`f1_bdc_extrema_part{1,2,3}*.log` e `f1_bdc_extrema.log`); tempo por data ~115 s em série, ~19 s com 8 conexões e ~11 s com 15;
  - sondagem: `bal_acc_val=0.9110 passed=True` (`outputs/runs/20261204-1607_sanity_probe`);
  - tabelas desta máquina em `outputs/tables/` (`f3_p_vs_b3`, `f3_p_vs_b3_val`, `f4_test`, `f4_val`), todas com `maquina = NVIDIA GeForce RTX 5050`; rodadas de `20261204-1612_p_mamba` a `20261204-1656_ref_mapbiomas`, todas com `git_commit` `f6ee159` e `git_dirty: false`;
  - `pytest -m "not network"`: 350 passaram (`outputs/logs/pytest_full_rtx5050.log`).
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - as tabelas desta máquina não se misturam com as da GTX 1650 (regra 1 do PLANO §0); os dados também podem diferir (SICAR, BDC e MapBiomas baixados de novo);
  - uma semente só; as colunas de referência ficam "—" até a interpretação dos pontos;
  - o teste de fumaça do P no mini (`20261204-1350_p_mamba`) saiu com `git_dirty: true`; é só fumaça;
  - o download foi interrompido e retomado três vezes (troca para o Miniforge, 8 e 15 conexões); a retomada refaz a data incompleta, porque `done[t]` só vira True depois dos três arrays;
  - o `conda init bash` foi bloqueado pelo controle de permissões; o aluno precisa rodá-lo para usar `conda activate` no terminal.

### [2026-12-04] F5 na RTX 5050: plano adaptado, Tasks 1–7 e 3 das 7 rodadas completas (pausa)
- Etapa: experimentos
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (sessão principal e orchestrator); implementadores e revisores com sonnet
- Pedido do aluno:
  - executar o plano da F5 com o agente orchestrator;
  - ao ver que o plano era da GTX 1650, adaptá-lo à RTX 5050 e rodar nesta máquina;
  - na sensibilidade do início (`07b`), contar todos os pixels dos recortes de `test` (opção a);
  - autorizar as 7 rodadas completas;
  - pausar depois da 3ª rodada, porque o computador vai ser desligado, e registrar onde a F5 parou, com commit.
- O que a IA fez:
  - **Branch e plano:**
    - criou a branch `f5-analise` a partir da `main` em `7c8788e`, que já tinha o plano (`3f2413c`);
    - adaptou o plano à RTX 5050 (`a0bfb71`, `162c757`): rodadas F3/F4 de referência `20261204-*`, `figure_run` em `20261204-1612_p_mamba`, tempos por época dos `metrics.json`, rodadas sem `--gold`, caminho completo do `conda` e a regra de as tabelas novas declararem a máquina.
  - **Manifesto:** gravou `outputs/manifests/f3_f4_runs_sha256.json`, com os 22 arquivos das 6 rodadas F3/F4 desta máquina e permissão só de leitura.
  - **Tasks 1–7 (orchestrator):**
    - commits `4c7241f` a `ee3d4d9`: variantes de data e de máscara, `--seed`, unidades de APP por imóvel, relatório por APP, `07b`/`07c`, figuras, aceites reais e fumaças no mini;
    - a Task 5 também alterou `evaluate.py` (`gold_metrics` com `k`, padrão 2).
  - **Rodadas completas:**
    - lançou as rodadas em série com um script fora do repositório (`~/f5run/f5_runner.sh`), com fila em `outputs/logs/f5_runner.log`;
    - a pedido do aluno, encerrou o script durante a 3ª rodada, sem interromper o treino (linha `PAUSE` na fila).
- Resultado:
  - **Testes:**
    - suíte `-m "not network"`: 395 passaram, 12 deselecionados;
    - aceites `test_f3_checkpoint_reproduces_pred` (0 pixels diferentes), `test_units_union_matches_dissolved_app` e `test_variants_forward_real_item`: passaram.
  - **APP:** `APP_UNITS n=72 area_ha=157.23 overlap_ha=4.53` (`outputs/logs/f5_app_units.log`).
  - **Rodadas completas**, todas com `git_commit` `ee3d4d9`, `git_dirty: false` e semente 2026 (`val_bal_acc` da melhor época, do `metrics.json`):

    | rodada | melhor época / rodadas | val_bal_acc |
    |---|---|---|
    | `20261204-1807_p_mamba_a1_nominal` | 22 / 30 | 0.9173 |
    | `20261204-1822_p_mamba_a1_nodate` | 13 / 21 | 0.8940 |
    | `20261204-1833_p_mamba_a3_keep` | 13 / 21 | 0.9061 |

  - **Onde a F5 parou:**
    - faltam 4 rodadas da Task 8, na ordem: P semente 2027, P 2028, B3 2027 e B3 2028 (comandos na Task 7, Passo 4, do plano; logs `outputs/logs/f5_train_{p,b3}_s{2027,2028}.log`);
    - depois vem a Task 9 inteira: avaliação, tabelas, relatório por APP, `07b` (opção a), figuras, auditoria, aceites, PLANO e PR.
    - Na retomada:
      - conferir que a árvore está limpa;
      - relançar só as 4 que faltam, uma por vez;
      - não refazer as 3 que já terminaram.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - as 4 rodadas restantes vão partir do commit desta entrada (só documentação), e não de `ee3d4d9`; o código é o mesmo, mas o `git_commit` delas vai diferir do das 3 primeiras;
  - os fatos de APP diferem um pouco dos medidos na GTX 1650 (296 contra 299 feições que tocam as Posses; área mínima e máxima por imóvel); a causa não foi investigada;
  - o 1º monitor tinha um erro de contagem e deu um falso "fim de rodada"; foi corrigido e não afetou o treino;
  - pendências menores das revisões das Tasks 1–7 ficam para a revisão final da Task 9 (lista em `.superpowers/sdd/2026-12-03-f5-analise/progress.md`, não versionado).

### [2026-12-06] F5 na RTX 5050: 4 rodadas restantes, Task 9 e PR
- Etapa: experimentos
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (sessão principal, orchestrator e revisão final); implementadores, auditor e revisores das tarefas com sonnet
- Pedido do aluno:
  - retomar a F5 depois da pausa de 04/12;
  - na parada da suíte, corrigir o aceite da F3 fixando as rodadas `20261204-1612_p_mamba` e `20261204-1629_b3` (opção a), num commit `fix:` separado (opção 1);
  - fechar a F5 com push e PR, sem merge.
- O que a IA fez:
  - **Rodadas restantes:** a sessão principal relançou as 4 rodadas que faltavam a partir de `2664999`, com a árvore limpa: P e B3 com as sementes 2027 e 2028, uma por vez (`~/f5run/f5_runner_resume.sh`, fila em `outputs/logs/f5_runner.log`), com monitor de erro, de `DONE` e de inatividade.
  - **Task 9 (orchestrator):**
    - avaliação das 7 rodadas novas, `07c`, `08_app_report.py`, `07b` (opção a, todos os pixels dos recortes de `test`) e `09_figures.py`, com a árvore limpa;
    - auditoria (`results-auditor`), aceites, suíte, decisões no PLANO §4.3/§4.6 e revisão final (opus);
    - commits `975145d` (fixação do aceite da F3), `bc08e92`, `30e372e` e `a528250`.
  - **Fechamento:** a sessão principal conferiu a suíte, o diff da branch e as tabelas, escreveu esta entrada, fez o push e abriu o PR.
- Resultado:
  - **Rodadas** (`val_bal_acc` da melhor época, do `metrics.json`):
    - P 2027 `20261206-1456_p_mamba` 0.9097;
    - P 2028 `20261206-1511_p_mamba` 0.9195;
    - B3 2027 `20261206-1528_b3` 0.9111;
    - B3 2028 `20261206-1540_b3` 0.9116;
    - todas com `git_dirty: false`.
  - **Tabelas** em `outputs/tables/f5_*.md` (RTX 5050); `f5_final_test.md`:
    - `p_mamba`: bal_acc 0.8902 ± 0.0082, f1_forest 0.8123 ± 0.0074 (3 sementes);
    - `b3`: bal_acc 0.8878 ± 0.0025, f1_forest 0.8065 ± 0.0069 (3 sementes).
  - **Ablações no test** (`f5_ablations_test.md`, bal_acc): P 0.8940, A1 nominal 0.8935, A1 sem data 0.8668, A3 keep 0.8823.
  - **APP** (`f5_app.md`, relatório `outputs/runs/20261206-1555_app_report`): 68 de 72 imóveis avaliados (1 sem pixel válido, 3 abaixo de `min_px`); MAE de F_j do P semente 2026 = 0.0903.
  - **Figuras:** 6 em `outputs/figures/`.
  - **Auditoria:** sem pendência.
  - **Suíte completa:** `415 passed, 1 warning` (`outputs/logs/f5_pytest_final.log`).
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - **Rodadas e dados:**
    - as rodadas da F5 têm dois `git_commit` (`ee3d4d9` nas 3 primeiras, `2664999` nas 4 últimas, que só difere por documentação);
    - a época passou de ~29 s (04/12) para ~35 s (06/12) no P, sem causa investigada.
  - **Por construção:** com k = 3 não há início em 2024 (o último início possível é 2023); a coluna 2024 de k = 3 em `f5_onset_k.md` é 0 (ressalva no PLANO §4.3, não na tabela).
  - **Pendentes de decisão do aluno:**
    - `tests/test_f3_real.py` e `tests/test_f5_real.py` dependem das pastas da RTX 5050 e falham na GTX 1650;
    - `tests/test_f4_real.py` tem a mesma fragilidade, embora passe hoje.
  - **Fora da F5:** as colunas `ref_*` ficam "—" até o CSV de referência ser interpretado.
  - **Adiados:** os achados menores que mudariam bytes de saídas gravadas (formatação de `nan`, split no `app_report`, λ fixos no código, `overlap_ha` com 3 ou mais sobreposições) ficam para uma regravação futura.

### [2026-12-06] Planejamento da F6 (escrita)
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5, com a skill `superpowers:writing-plans`
- Pedido do aluno: planejar a F6 depois do merge do PR #6. Nas perguntas da IA, o aluno decidiu:
  - escrever sem os pontos de referência;
  - a IA rascunha todo o texto e o aluno revisa;
  - Overleaf;
  - artigo em português;
  - depois de ler o plano, deixar os 4 slides para uma tarefa futura, fora da F6.
- O que a IA fez:
  - leu o PLANO (§0, §1, §4.2–4.6, §5–§7), o roteiro completo (preâmbulo, figura do pipeline, as 27 referências e a seção de uso de IA), a skill `registro-uso-ia` e a lista de tabelas e figuras da F5;
  - conferiu que não há LaTeX em nenhuma das duas máquinas;
  - criou a branch `f6-escrita` a partir da `main` em `6dc24d8`;
  - escreveu `docs/superpowers/plans/2026-12-06-f6-escrita.md`, com 9 tarefas: ativos do artigo e guarda de números, esqueleto, dois rascunhos, revisão do aluno, revisão independente, README, relatório de IA e fechamento.
- Resultado: plano aprovado pelo aluno; commit `docs: add F6 writing plan` na branch `f6-escrita`. O aluno aprovou também as quatro propostas:
  - citar o BDC e o CAR/SICAR (referências novas);
  - versionar as cópias das figuras e das tabelas em `article/`;
  - as 4 figuras do artigo (`fig_maps_2025`, `fig_onset`, `fig_app_indicator` e `fig_trajectories`);
  - copiar o registro do Claude Cowork para `docs/relatorio_uso_ia/registro_cowork.md`.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - **Dependência do aluno:** o relatório de IA depende da cópia do registro do Claude Cowork (projeto "TCC Jean"), que a IA não acessa daqui.
  - **Execução:** a F6 será executada numa nova conversa, com o prompt gerado nesta sessão.

### [2026-12-07] Slides da apresentação (4 slides)
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: montar os 4 slides planejados, "o mais didático possível", enquanto o aluno revisa o artigo (Task 4 da F6).
- O que a IA fez:
  - leu o PLANO (§5 e §7, linha da F6), o plano da F6 (que deixou os slides para uma tarefa à parte), o cronograma do roteiro ("4 slides e apresentação oral de 5 minutos"), `article/main.tex`, `article/tables/*.tex` e as figuras de `article/figures/`;
  - escreveu o plano curto `docs/superpowers/plans/2026-12-07-slides.md`;
  - criou `slides/main.tex` (Beamer 16:9, 4 quadros): problema e pergunta; método em 5 passos (congelado × treinado; P × B3); resultado P × B3 com gráfico de barras e desvios; indicador por APP, limitações e próximos passos;
  - conferiu por grep que todo número de resultado dos slides aparece em `article/main.tex` ou `article/tables/*.tex`.
- Resultado: `slides/main.tex` e o plano, ambos não versionados (sem commit). As figuras são lidas de `../article/figures/`.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - **Não compilado:** não há LaTeX nas máquinas. O layout (texto que transborda, recorte `trim` da figura de APP) precisa ser conferido no Overleaf.
  - **Interpretações a confirmar:** 4 quadros no total, com o título como faixa no quadro 1; `fig_trajectories` fora; P-LTAE, B2 e B1 só numa nota "1 semente, sem conclusão".
  - **Fonte dos números:** esta máquina (GTX 1650) não tem as tabelas da F5. Os números vêm do artigo, que as copiou das tabelas auditadas da RTX 5050.

### [2026-12-07] Roteiro de fala dos slides
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: escrever o roteiro de fala da apresentação de 5 minutos (oferecido pela IA ao entregar os slides).
- O que a IA fez: criou `slides/roteiro_fala.md`, com a fala de cada um dos 4 slides (~75 s cada), indicações de onde apontar e respostas curtas a perguntas prováveis.
- Resultado: `slides/roteiro_fala.md`, sem commit. Os números falados são os mesmos dos slides; nenhum número novo.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: o tempo foi estimado pela contagem de palavras, não cronometrado.

### [2026-12-07] Ajustes de layout no artigo (turma, Eq. 3, Tabelas I e II)
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: remover a turma pendente do cabeçalho; corrigir a Eq. (3) (ano de início) e as Tabelas I e II, que ultrapassam a largura da coluna no PDF.
- O que a IA fez:
  - `article/main.tex`: tirou "Turma: [turma]" do bloco do autor; quebrou a Eq. (3) em duas linhas (`aligned`); criou no preâmbulo o macro `\fittable`, que reduz um `tabular` só quando ele passa de `\linewidth` (uma coluna em `table`, a página em `table*`; a primeira versão usava `\columnwidth`, que não muda em `table*`, e foi corrigida na mesma sessão);
  - `scripts/10_paper_assets.py`: opção `fit` por tabela, que envolve o `tabular` em `\fittable{...}`; `configs/paper.yaml`: `fit: true` em `final_test` e `ablations_test`;
  - `article/tables/final_test.tex` e `ablations_test.tex`: editadas à mão, igual ao que o gerador produz (esta máquina não tem as tabelas da F5 para regenerar); nenhum número mudou;
  - `tests/test_paper_assets.py`: dois testes novos (o `fit` não muda o conteúdo; as tabelas versionadas seguem a opção `fit` do config).
- Resultado: mudanças na `main`, sem commit.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: não compilado (sem LaTeX). A Tabela III (APP, 8 colunas) provavelmente também passa da coluna e não foi alterada, porque não fazia parte do pedido.

### [2026-12-07] Tabela III em duas colunas
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: fazer a Tabela III (indicador por APP) ocupar as duas colunas, na página seguinte.
- O que a IA fez: opção `wide` no `scripts/10_paper_assets.py` (`table*` com `[t]`); `wide: true` e `fit: true` na tabela `app` de `configs/paper.yaml`; `article/tables/app.tex` editada à mão igual ao gerador (sem mudar números); teste novo para `wide` e teste das tabelas versionadas estendido.
- Resultado: mudanças na `main`, sem commit.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: não compilado. Com 8 colunas, a tabela pode ainda ser reduzida pelo `\fittable` para caber na largura da página.

### [2026-12-07] Posição das figuras e tabelas de Resultados
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: as figuras estavam partindo a lista de referências em dois blocos no PDF.
- O que a IA fez: em `article/main.tex`, moveu os 7 flutuantes de Resultados (Tabelas I–III e as figuras `fig:maps_2025`, `fig:app_indicator`, `fig:onset` e `fig:trajectories`), que estavam todos depois da última subseção, para o início da seção ou da subseção que os cita. Só a posição mudou: o arquivo tem as mesmas linhas de antes, conferido por comparação. A numeração das figuras passou a seguir a ordem em que o texto as cita (mapa 2025, APP, ano de início, trajetórias).
- Resultado: mudança na `main`, sem commit.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: não compilado. Se a lista de referências ainda for partida, a alternativa é um `\clearpage` antes das referências.
### [2026-12-07] Interpretação assistida dos 200 pontos de referência cegos
- Etapa: dados
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: avaliar os pontos gold salvos em `data/gold1/` para que o aluno só revise; salvar numa pasta separada as imagens de cada ponto junto com o resultado. O aluno decidiu: não registrar o método no plano ainda; usar `data/gold1/` só como entrada, sem alterar configs.
- O que a IA fez:
  - copiou `configs/data.yaml` para `outputs/gold_interpretacao/data_gold1*.yaml`, com os caminhos do gold apontando para `data/gold1/`;
  - gerou as fichas anuais de 65 px (`fichas/`) e de 21 px (`fichas_zoom/`) com `scripts/03d_reference_chips.py`, e uma tabela de apoio de NDVI por ponto e ano (`apoio_valores.py`, `apoio_valores.csv` e `apoio_ndvi_resumo.txt`);
  - interpretou visualmente os 200 pontos (B001–B200), usando só o CSV cego, sem abrir o mapa de ids, sem estratos, sem MapBiomas e sem predições dos modelos. Gravou os rótulos anuais, a confiança e a justificativa em `rotulos_ia.csv`;
  - montou `pontos_referencia_cego_ia.csv`, com `fonte` = "IA-BDC pendente revisao", e a página `revisao.html` (gerada por `gerar_revisao.py`);
  - rodou `03c_reference_blind.py --step check` com `data_gold1_check.yaml`.
- Resultado:
  - os arquivos estão em `outputs/gold_interpretacao/` (não versionado);
  - o check deu `CHECK complete=200/200 errors=0`;
  - nos 1800 rótulos ponto-ano há 633 de 1, 512 de 0 e 655 de −1;
  - a confiança é alta em 28 pontos, média em 83 e baixa em 89;
  - não foram rodados `merge` nem avaliações com `--gold`.
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - **Mesma fonte dos modelos:** os rótulos vêm só do cubo BDC (10 m, medianas anuais), o mesmo dado que alimenta os modelos, sem imagem de alta resolução. Isso precisa constar no artigo se os pontos forem usados.
  - **Muitos −1:** 51 pontos ficaram −1 em todos os anos (bordas, faixas estreitas, pixels mistos).
  - **Silvicultura:** a distinção entre silvicultura e mata nativa é incerta. Corte seguido de rebrota homogênea rápida foi tratado como silvicultura (por exemplo B158, B065/B134).
  - **Estratos expostos:** B001 e B002 tiveram o estrato exposto numa leitura anterior e devem ser revistos com atenção.
  - **Janelas cortadas:** os pontos perto da borda do recorte têm janelas cortadas (por exemplo B011, B033, B163, B171 e B191).
  - **Composições ruins:** as composições de 2019 de B051 e B083 têm artefatos, e as de 2025 de B153 e B162 parecem atípicas.

### [2026-12-07] Revisão Google Earth dos pontos gold (amostra estratificada)
- Etapa: dados
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: rotular ano a ano (2017–2025) os pontos de referência cegos com o histórico do Google Earth Web pelo Claude in Chrome; reduzir de 200 para 50 pontos por sorteio estratificado (aproveitando os já processados); acelerar com uma imagem por ano e sem salvar capturas; por fim, encerrar com os pontos já feitos e montar um planejamento para completar o projeto.
- O que a IA fez: criou `outputs/gold_interpretacao/sortear_50.py` (semente 20261207; lê só `id_cego` e `estrato` de `data/gold1/mapa_ids_cego.csv`, com a autorização do aluno) e `amostra_50.txt`; rotulou os pontos no Google Earth Web e gravou `outputs/gold_interpretacao/rotulos_ge.csv` (critérios em `google_earth/CRITERIOS.md`); salvou capturas em `google_earth/<id>/` só até o B158. Tentou paralelizar com uma segunda conversa (`ordem_parte1.txt`, `ordem_parte2.txt`, `copy_ge_parte2.ps1`, `PROMPT_parte2.md`), mas a tentativa não funcionou e foi abandonada; esses arquivos ficaram como resíduo.
- Resultado: `rotulos_ge.csv` com 47 pontos válidos (valores 1/0/−1). São 37 da amostra de 50 e 10 processados antes do sorteio (B003, B007, B014, B044, B095, B096, B101, B102, B123, B171). Ficaram sem rótulo 13 pontos da amostra: B057, B087, B115, B167, B172, B175, B177, B180, B186, B190, B191, B192 e B194. 13 pontos ficaram −1 em todos os anos. Não houve merge, avaliação nem alteração de `data/gold1/` ou `rotulos_ia.csv`.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: os rótulos são interpretação visual da IA, ainda não revisados pelo aluno; a distância à borda é estimada a olho; as datas do Google Earth não cobrem todos os anos (houve interpolação, listada em `anos_interpolados`), e os pontos com base em 2023 ficaram −1 em 2024–2025; a separação entre silvicultura e mata nativa é incerta (ex.: B143, B153); do B004 em diante não há captura salva; a redução de 200 para 50 pontos ainda precisa ser registrada no PLANO com a aprovação do aluno.

### [2026-12-07] Amostra de 50 pontos: registro no PLANO e preparação da avaliação
- Etapa: dados
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: aprovou três decisões (liberar as métricas nos pontos de referência, registrar no PLANO a redução de 200 para 50 pontos e deixar os 10 pontos de fora do sorteio fora das métricas principais), pediu que fossem registradas no PLANO e que o planejamento seguisse.
- O que a IA fez: abriu a branch `gold-ge-50`; registrou as decisões no PLANO §3.4 e trocou no CLAUDE.md a regra dos pontos de referência (mantida a proibição do 03b na RTX 5050). Criou `outputs/gold_interpretacao/concordancia_ge_ia.py`, que grava `concordancia_ge_ia.csv` e `divergencias_ge_ia.csv`, e `montar_cego_ge.py`, que grava `pontos_referencia_cego_ge.csv` e `amostra_rotulada.txt`. No código, acrescentou o parâmetro `sample` em `check_blind` e `merge_blind`, a opção `--sample` no `03c` (grava em `paths.gold_eval` e recusa se o arquivo existir) e `gold_eval_path` em `evaluate.py`, usado também no `07b`. Acrescentou testes em `tests/test_reference_blind.py` e `tests/test_evaluate.py` e criou `configs/data_gold50.yaml`. Contou os pontos por split e estrato, lendo do mapa só `id_cego` e `estrato`. Rodou `03c --step check --sample`.
- Resultado: 447 testes passando (`-m "not network and not gpu"`). `CHECK complete=37/37 errors=0`. Dos 37 pontos sorteados e rotulados, 35 caem no split test e 2 no val; 25 dos do test têm algum ano 0 ou 1. A concordância entre Google Earth e IA foi de 141 em 146 pares válidos; as 5 divergências estão em B069 (4 anos) e B001 (1 ano). Não houve merge nem `07 --gold`, que aguardam a revisão do aluno e o commit.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: a concordância compara duas interpretações feitas pela IA, não a verdade de campo; muitos anos ficaram −1 nas duas fontes (só 146 dos 333 pares são válidos); o `configs/data.yaml` aponta para `data/gold/`, que não existe nesta máquina, por isso foi criada a cópia `configs/data_gold50.yaml`, que aponta para `data/gold1/`; as mudanças ainda não têm commit.

### [2026-12-07] Avaliação nos 37 pontos de referência da amostra
- Etapa: experimentos
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: fazer o commit; o aluno informou que revisou e aprovou os pontos.
- O que a IA fez: trocou a `fonte` em `montar_cego_ge.py` para "IA-GoogleEarth revisado pelo aluno 2026-12-07" e regenerou o CSV cego; fez o commit `d2aac9a` na branch `gold-ge-50`; rodou `03c --step merge --sample`, que gravou `data/gold1/pontos_referencia_50.csv`; rodou `07_evaluate.py --gold --split test` com `--from-eval` sobre as 10 rodadas da tabela final da F5 e `07c_final_table.py` com os mesmos grupos, todos com `configs/data_gold50.yaml`. Logs em `outputs/logs/f6_gold50_eval_test.log` e `f6_final_gold50_test.log`.
- Resultado: `gold_test.json` gravado em cada rodada, com o commit `d2aac9a` e `git_dirty` False. Tabelas novas em `outputs/tables/f6_gold50_test.md` e `f6_final_gold50_test.md`; as tabelas da F5 não mudaram. São n = 192 pares ponto-ano com 0 ou 1, 73 do estrato ganho e 17 pontos completos para a métrica de início. Todas as rodadas são da RTX 5050.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: o n é pequeno (192 pares, só 17 pontos na métrica de início), e o desvio entre sementes do p_mamba nos pontos é grande; a ordem dos modelos nos pontos difere da ordem por pixel contra o MapBiomas; os rótulos vêm do Google Earth interpretado pela IA, com a revisão do aluno; só o split test foi avaliado (o val tem só 2 pontos da amostra).

### [2026-12-07] Pontos de referência no artigo e auditoria
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: seguir para o passo 5 (levar ao artigo os resultados nos pontos de referência); quando o auditor terminar, corrigir, fazer o commit e abrir o PR da branch `gold-ge-50`.
- O que a IA fez: criou `outputs/gold_interpretacao/resumo_amostra.py`, que grava `outputs/tables/f6_gold50_amostra.md` com o n por estrato e os pontos completos com e sem início. Acrescentou a tabela `gold_test` e as fontes de números em `configs/paper.yaml` e regenerou `article/tables/`. Editou `article/main.tex`: resumo, subseção "Pontos de referência" nos dados, Ref, métricas, circularidade, subseção de resultados, ano de início, discussão, divergências, limitações, conclusão e uso de IA. Rodou o agente `results-auditor` e corrigiu o que ele apontou. Atualizou no PLANO §3.4 que o aluno revisou e aprovou os rótulos.
- Resultado: o auditor confirmou todos os números contra `outputs/`. As correções foram:
  - o empate entre P e B3 agora vale só para a acurácia balanceada e o F1;
  - o n passou a ser de 25 pontos, e não de 192 pares independentes (9 pontos no estrato de ganho);
  - os 17 pontos completos não têm início, então a coluna do início mede só inícios falsos em séries estáveis, e o acerto do ano continua sem medida;
  - a amostra é estratificada pelo MapBiomas e não ponderada;
  - a divergência do MapBiomas está no mesmo nível da de P e pode vir em parte da própria referência.

  A suíte passou com 447 testes, incluindo a proveniência dos números do artigo.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: o PDF não foi compilado (não há LaTeX na máquina WSL); antes do auditor, a IA tinha descrito ao aluno a coluna do início como acerto do ano de início, o que estava errado.

### [2026-12-07] Slides atualizados com os pontos de referência
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: atualizar os slides numa branch separada, porque ainda diziam que os pontos de referência não foram interpretados.
- O que a IA fez: abriu a branch `slides-pontos-ref` a partir da `gold-ge-50`. Em `slides/main.tex`, acrescentou ao quadro "a avaliação é circular" (slide 3) uma frase sobre os 25 pontos e reescreveu o quadro de limitações e próximos passos (slide 4). Em `slides/roteiro_fala.md`, ajustou as falas dos slides 3 e 4 e as perguntas prováveis.
- Resultado: os slides e o roteiro estão coerentes com o artigo da branch `gold-ge-50`. Os números citados (25 pontos, 0,0826) vêm de `outputs/tables/f6_gold50_amostra.md` e `f6_final_gold50_test.md`.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: os slides não foram compilados (não há LaTeX no WSL), e o quadro do slide 3 pode ter estourado o espaço; o slide 3 ganhou cerca de 40 palavras de fala (uns 15 a 20 s).

### [2026-12-07] F6: busca de literatura, Tasks 1–9 (exceto README), revisão de referências e PR
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5 (sessão principal e orchestrator), com a ferramenta advisor; subagentes general-purpose (opus e sonnet), model-engineer (sonnet), results-auditor (sonnet) e web-fetch; conector FastTrack Literature (OpenAlex/Crossref)
- Pedido do aluno: executar o plano da F6 com o orchestrator; refazer a busca de literatura do roteiro; aplicar as revisões do artigo (Uso de IA e referências); cortar o artigo para 8 páginas; incluir o link do repositório renomeado (`Jibabk/ProjetoFinalRNAP_UnB2026`), a frase de objetivo atingido na Conclusão e a Turma 01; escrever o relatório de IA sem o registro do Cowork; adiar o README; por falta de tempo até a entrega, pular as confirmações de página e manter os `\pendente` do relatório; fazer commit, push e merge.
- O que a IA fez:
  - busca no FastTrack (6 consultas, 120 registros, log em `outputs/logs/f6_fasttrack_search.md`); o aluno decidiu não incluir trabalho novo;
  - Tasks 1–4 pelo orchestrator (PR #7, merge feito pela IA a pedido do aluno);
  - Task 5 na sessão principal (`e53808c`): parágrafo de Uso de IA com as ferramentas e as etapas revisadas pelo aluno; conferência das 30 referências no Crossref/OpenAlex/arXiv e nos PDFs; correções em silva2020 (Silva Junior), pcj_conservador (título real do PDF), SICAR (URL de download e data), volume/páginas faltantes; remoção de olofsson2014 (não aprovada pelo aluno);
  - Tasks 6, corte, edições aprovadas, 8 e 9 (Passos 4–5) pelo orchestrator: `c065b7c`, `e627c69`, `7e4b816`, `5417a90`, `5eaff5c`; README guardado na branch local `f6-readme-adiado` (`853468e`), sem revisão.
- Resultado: artigo sem `\pendente`, 29 referências; relatório em `docs/relatorio_uso_ia/relatorio_uso_ia.tex`; suíte `465 passed, 0 failed, 0 skipped` (`outputs/logs/f6_pytest_final.log`).
- Verificação humana: a preencher pelo aluno
- Limitações/erros:
  - as páginas do artigo depois do corte (era 9) e as 2 páginas do relatório (1111 palavras, contagem crua) não foram conferidas antes do merge, por decisão do aluno;
  - o relatório tem 5 `\pendente` de verificação humana, mantidos por decisão do aluno;
  - a revisão final opus da branch e a revisão do commit do PLANO foram puladas pelo prazo;
  - o registro do Claude Cowork não foi incorporado ao relatório;
  - o README (Task 7) continua pendente.

### [2026-12-09] F6: README integrado e revisado
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: depois da entrega do artigo e do relatório de IA, continuar a F6 só com a revisão e a correção do README (sem alterar artigo nem relatório).
- O que a IA fez: integrou o README (Task 7) na main pelo PR #14; na branch f6-readme-review, conferiu as flags dos scripts, os configs e os logs citados no README.md, corrigiu seis nomes de log que não batiam com outputs/logs/, acrescentou logs aos comandos do 03_app_layers.py, alinhou a nota do 03b_reference_points.py ao CLAUDE.md e incluiu uma nota sobre o conda fora do PATH no WSL. Rodou git diff --check e tests/test_paper_numbers.py.
- Resultado: README.md corrigido na branch f6-readme-review (PR para a main); 15 testes de test_paper_numbers passaram.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: o log f2_tokens_probe_date.log (nome do plano da F2) não existe em outputs/logs/ na RTX 5050 e foi mantido como no plano; a linha do PLANO §7 que diz que o README foi adiado não foi atualizada; a revisão final da F6 por um revisor independente não foi feita.

### [2026-12-09] F6: revisão final e correções de documentação
- Etapa: escrita
- Ferramenta: Claude Code (VS Code), modelo claude-opus-5-5
- Pedido do aluno: explicar o §7 do PLANO, fazer a revisão final da F6 e aplicar as correções de documentação apontadas.
- O que a IA fez: um subagente revisor (só leitura) revisou 6dc24d8..a9e08eb (plano da F6, números do artigo contra outputs/tables/, referências, README, versionamento) e rodou a suíte completa. Na branch f6-revisao-final: README (logs dos comandos da F5, frase da máquina nas tabelas, -m "not weights" num clone sem dados), PLANO §1 (nome do repositório), §5 (árvore atualizada) e §7 (entrega, conferências puladas, README integrado), slides/roteiro_fala.md (sem ordenar B1 e B2, de uma semente só).
- Resultado: suíte completa na revisão com 465 passed, 0 failed, 0 skipped; nenhum problema crítico; correções num PR para a main.
- Verificação humana: a preencher pelo aluno
- Limitações/erros: achados sobre o artigo e o relatório já entregues ficam só como registro (o "empataram" da Conclusão nos pontos não vale para ref_onset_exact; resumo com cerca de 240 palavras; legenda das ablações sem a semente; \pendente no relatório). O número de páginas do PDF não foi conferido.
