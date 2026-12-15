# Tasks: Compressão de LLMs em português com redes tensoriais

**Input**: `spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md`.

**Tests**: obrigatórios em toda história (constituição, Princípio III, prevalece sobre o template). Todo
gate novo é visto reprovando com entrada sabotada antes de ser aceito; o relatório da tarefa mostra a
saída da reprovação e da aprovação.

**Formato**: `[ID] [P?] [Story] descrição` + `blockedBy` (dependência real), `conflictKeys` (colisão de
arquivos/recursos, não é dependência), `risco`. `[P]` = pode rodar em paralelo com outra tarefa pronta sem
colisão de `conflictKeys`.

**Regras de execução para todo agente**: ler `.specify/memory/constitution.md` e os contratos antes de
codar; Python 3.12 via `uv`; gravar texto em UTF-8; commit autônomo em branch de feature
(`t/<ID>` a partir de `001-tensor-compression`), Conventional Commits em inglês; **sem push, sem merge, sem
publicar nada** (PyPI, Hugging Face, GitHub); nenhum script fecha processos; resultado verde só vale em
árvore limpa; o que não verificar é `UNVERIFIED`.

## Fase 1 — Setup

- [ ] T001 Setup do projeto em `pyproject.toml`, `uv.lock`, `LICENSE` (MIT, Anthony Oliveira), `src/tnllm/__init__.py`, `src/tnllm/resources.py`,
  `src/tnllm/cli.py` (só `tnllm resources`), `tests/conftest.py` (marcador `slow`), `README.md` (esqueleto
  com as seções da US5, na ordem, e marcadores `<!-- results:start/end -->`), `docs/conceitos.md` (rascunho
  para leigos) com 2 diagramas Mermaid (conceito matriz → cadeia de núcleos com χ; fluxo modelo →
  compressão → healing → avaliação → publicação). blockedBy=[]; conflictKeys=[pyproject,readme,docs,cli];
  risco=médio. Verificar e registrar: `torch.cuda.is_available()` com cu128, instalação do bitsandbytes no
  Windows, versões exatas. Testes: import, `tnllm resources` retorna RAM/VRAM, teste de contrato do README
  (seções na ordem; reprova se uma seção for removida).

## Fase 2 — US1 Comprimir (P1) 🎯 MVP

- [ ] T002 [US1] Fatoração e TT-SVD em `src/tnllm/factorize.py`, `src/tnllm/ttsvd.py`,
  `tests/unit/test_ttsvd.py`. blockedBy=[T001]; conflictKeys=[ttsvd]; risco=médio. Regra de fatoração e
  preenchimento (plan, decisão 1); χ máximo reconstrói com erro relativo ≤ 1e-5 em float32; contagem de
  parâmetros bate com a fórmula; comparação com `tensorly` como referência; teste sabotado (núcleo × 1,01)
  reprova.
- [ ] T003 [US1] `MPOLinear` em `src/tnllm/mpo_linear.py`, `tests/unit/test_mpo_linear.py`.
  blockedBy=[T002]; conflictKeys=[mpo_linear]; risco=médio. Forward por contração sem materializar a
  matriz densa (teste que detecta materialização); equivalência com a camada densa em χ máximo (1e-4 fp32,
  1e-2 relativo bf16); gradiente flui para os núcleos; bias suportado.
- [ ] T004 [US1] Aplicação ao modelo em `src/tnllm/compress.py`, extensão de `src/tnllm/resources.py`,
  `tests/integration/test_compress.py`. blockedBy=[T003]; conflictKeys=[compress,resources]; risco=médio.
  Seleção por `fnmatch`, relatório por camada (antes/depois/χ/preenchimento), contagem de `weight_bytes`
  (plan, decisão 4), processamento camada a camada, pré-checagem de memória com saída 3. Teste com modelo
  Llama minúsculo aleatório criado no teste (sem download).
- [ ] T005 [US1] Checkpoint em `src/tnllm/checkpoint.py`, `tests/integration/test_checkpoint.py`.
  blockedBy=[T004]; conflictKeys=[checkpoint]; risco=médio. Formato de `contracts/checkpoint-format.md`;
  carregar com rede desligada; geração idêntica antes/depois de salvar no modelo minúsculo; teste `slow`:
  Tucano-160m comprimido gera texto.

## Fase 3 — US2 Medir contra baselines (P1)

- [ ] T006 [P] [US2] Núcleo de avaliação em `src/tnllm/evaluate/perplexity.py`, `src/tnllm/evaluate/speed.py`,
  `src/tnllm/config.py` (validação estrita do YAML), `src/tnllm/results.py` (escrita do JSON, ambiente,
  `git_dirty`), `tests/unit/test_perplexity.py`, `tests/contract/test_config.py`,
  `tests/contract/test_results.py`. blockedBy=[T001]; conflictKeys=[evaluate,schema]; risco=médio.
  Perplexidade por janela deslizante igual ao cálculo manual no modelo minúsculo; config sem `revision`
  reprova; resultado com campo faltando sem `missing` reprova; velocidade com eventos CUDA (fallback CPU
  nos testes).
- [ ] T007 [US2] Baselines em `src/tnllm/baselines/quant_bnb.py`, `src/tnllm/baselines/svd_flat.py`,
  `tests/integration/test_baselines.py`. blockedBy=[T004,T006]; conflictKeys=[baselines]; risco=médio.
  int8 e NF4 (bitsandbytes); SVD plana com bytes iguais aos do MPO ±2% (teste); bytes contados igual ao
  MPO.
- [ ] T008 [P] [US2] Harness em `src/tnllm/evaluate/harness.py`, `tests/integration/test_harness.py`.
  blockedBy=[T006]; conflictKeys=[harness]; risco=médio. `lm-evaluation-harness-pt` com commit fixado,
  `faquad_nli`, modo piloto; resultado entra no JSON; respostas inválidas contadas.
- [ ] T009 [US2] CLI e piloto real em `src/tnllm/cli.py` (`compress`, `evaluate`, `run`),
  `configs/tucano160m-pilot.yaml`, `results/tucano160m-pilot/`. blockedBy=[T005,T007,T008];
  conflictKeys=[cli,results]; risco=alto. Rodar o quickstart na máquina-alvo com no máximo 1 agente
  pesado ativo; commitar resultados do piloto; registrar picos e tempo total (SC-005).

## Fase 4 — US5 Página principal (P1, evolui com as histórias)

- [ ] T010 [P] [US5] Relatório em `src/tnllm/report/figures.py`, `src/tnllm/report/readme.py`,
  `src/tnllm/cli.py` (`report`), `tests/contract/test_report.py`, `tests/fixtures/results/`.
  blockedBy=[T006]; conflictKeys=[report,readme,cli]; risco=médio. Gráfico tamanho × qualidade em SVG com
  todas as variantes, tabela em `docs/resultados.md` e bloco do README entre marcadores, a partir de
  fixtures; `report --check`; teste sabotado: alterar um resultado de fixture tem de mudar a figura e o
  bloco; resultado com `git_dirty: true` é recusado; figuras com legenda e texto alternativo.

## Fase 5 — US3 Healing (P2)

- [ ] T011 [US3] Re-treino em `src/tnllm/heal.py`, `src/tnllm/cli.py` (`heal`), `tests/integration/test_heal.py`.
  blockedBy=[T005,T006]; conflictKeys=[heal,cli]; risco=alto. Treina núcleos com orçamento fixo (tokens e
  minutos), checkpointing de gradiente, batch 1; split de treino disjunto da avaliação por hash (teste de
  interseção vazia, sabotado com um item repetido); no modelo minúsculo a perplexidade cai.

## Fase 6 — Rodadas publicáveis

- [ ] T012 [US2] [US3] Experimentos completos em `configs/tucano160m.yaml`, `configs/tucano630m.yaml`,
  `configs/qwen3-0.6b.yaml` (opcional), `results/`. blockedBy=[T009,T010,T011]; conflictKeys=[results,readme];
  risco=alto. ≥ 3 valores de χ por modelo, com e sem healing, todos os baselines obrigatórios, split
  completo, árvore limpa; Kaggle documentado se a máquina não bastar; `tnllm report` atualiza README e
  figuras. SC-002, SC-003, SC-004.

## Fase 7 — US4 Publicação (P3) e acabamento

- [ ] T013 [US5] Documentação final em `README.md`, `docs/conceitos.md`, `docs/uso.md`, `docs/metodologia.md`,
  `docs/resultados.md`. blockedBy=[T012]; conflictKeys=[readme,docs]; risco=médio. README nas seções da US5
  com resultado principal no topo, limites honestos e resumo em inglês; 3 perguntas de compreensão em
  `docs/` para o teste com leitores (SC-007 é feito por pessoas: o agente marca `UNVERIFIED`).
- [ ] T014 [US4] Empacotamento e trava de publicação em `pyproject.toml`, `src/tnllm/publish.py`,
  `src/tnllm/model_card.py`, `tests/integration/test_package.py`. blockedBy=[T005,T010];
  conflictKeys=[pyproject,checkpoint]; risco=médio. `uv build`; instalar o wheel em ambiente limpo e rodar
  o exemplo do README; cartão de modelo gerado do resultado; licença não permitida sai com código 4 (teste
  sabotado). **Upload real para PyPI/Hugging Face é `critical`: não executar; só o mantenedor libera.**
- [ ] T015 Verificação final em `specs/001-tensor-compression/verificacao.md`. blockedBy=[T012,T013,T014];
  conflictKeys=[docs]; risco=alto. Rodar SC-001..SC-008 em árvore limpa a partir do commit final, com saída
  real; listar `UNVERIFIED`; conferir autoria dos commits, ausência de segredos e de arquivos de modelo no
  histórico.

## DAG

| ID | blockedBy | conflictKeys | risco |
|---|---|---|---|
| T001 | — | pyproject, readme, docs, cli | médio |
| T002 | T001 | ttsvd | médio |
| T003 | T002 | mpo_linear | médio |
| T004 | T003 | compress, resources | médio |
| T005 | T004 | checkpoint | médio |
| T006 | T001 | evaluate, schema | médio |
| T007 | T004, T006 | baselines | médio |
| T008 | T006 | harness | médio |
| T009 | T005, T007, T008 | cli, results | alto |
| T010 | T006 | report, readme, cli | médio |
| T011 | T005, T006 | heal, cli | alto |
| T012 | T009, T010, T011 | results, readme | alto |
| T013 | T012 | readme, docs | médio |
| T014 | T005, T010 | pyproject, checkpoint | médio |
| T015 | T012, T013, T014 | docs | alto |

Ordem topológica: T001 → {T002, T006} → {T003, T008, T010} → T004 → {T005, T007} → {T009, T011, T014} →
T012 → T013 → T015. Colisões a serializar: T009/T010/T011 (cli), T010/T012/T013 (readme), T005/T014
(checkpoint). Máximo de 3 tarefas simultâneas e 1 de risco alto; com RAM livre < 2 GB, 1 agente por vez.

## Rastreabilidade

| Requisito | Tarefas |
|---|---|
| FR-001, FR-002, FR-003 | T002–T005 |
| FR-004, FR-005, FR-006 | T006–T010, T012 |
| FR-007, FR-011 | T011 |
| FR-008 | T014 |
| FR-009 | T006, T009 |
| FR-010 | T004 |
| FR-012–FR-015 | T001, T010, T013 |
| SC-001 | T002, T003 |
| SC-002–SC-004 | T012 |
| SC-005 | T009 |
| SC-006 | T014 |
| SC-007, SC-008 | T010, T013 |
