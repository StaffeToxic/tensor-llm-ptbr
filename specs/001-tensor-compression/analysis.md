# /speckit.analyze — 001 (2026-12-15)

| ID | Severidade | Achado | Correção |
|---|---|---|---|
| A1 | CRITICAL | `results-schema` invalidava resultado com árvore suja, mas o próprio pipeline grava `results/`, figuras e o bloco do README: todo resultado nasceria inválido, e o agente tenderia a "resolver" removendo o gate. | `git_dirty` passa a ignorar só as saídas do pipeline (contracts/results-schema.md). |
| A2 | HIGH | Constituição define código MIT, mas nenhuma tarefa criava `LICENSE`. | T001 inclui `LICENSE`. |
| A3 | MEDIUM | SC-007 depende de leitores humanos; nenhum agente consegue cumprir. | T013 prepara as perguntas e marca `UNVERIFIED`; o mantenedor faz o teste. |
| A4 | MEDIUM | Upload para PyPI/Hugging Face é ação externa irreversível. | T014 só prepara; upload é `critical`, liberado pelo mantenedor (research D10). |
| A5 | LOW | Formas de exemplo do Tucano-160m nos contratos (768/3072) são ilustrativas. | T002/T004 leem a `config.json` real; nenhuma regra depende do exemplo. |

Cobertura: todo FR e SC tem tarefa (tabela de rastreabilidade em tasks.md). Constitution Check sem
violação. Sem ciclos no DAG; contratos (T001, T006) antes dos consumidores.
