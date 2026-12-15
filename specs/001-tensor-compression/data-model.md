# Data Model — 001

| Entidade | Onde vive | Campos principais | Contrato |
|---|---|---|---|
| Modelo-fonte | `model` na config | id, revision, license, dtype | experiment-config |
| Configuração de experimento | `configs/*.yaml` | variantes, avaliação, heal, recursos | experiment-config |
| Especificação de compressão | variante `kind: mpo` | targets, bond_dim, factors, quantize_remaining | experiment-config |
| Variante | runtime + checkpoint | kind, label, params | checkpoint-format |
| Núcleo MPO | `mpo_cores.safetensors` | forma (r_{i-1}, o_i, i_i, r_i) | checkpoint-format |
| Resultado | `results/<exp>/<label>.json` | size, quality, speed, memory, heal, environment | results-schema |
| Relatório | `docs/figures/*.svg`, `docs/resultados.md`, bloco do README | derivado dos resultados | cli (`report`) |

Relações: uma configuração tem N variantes; cada variante gera 1 resultado e, se comprimida, 1
checkpoint; o relatório lê todos os resultados com `git_dirty: false`.

Estados de um resultado: `piloto` (com `--pilot`, não entra no README) → `publicável` (split completo,
árvore limpa). O relatório marca a quebra de série quando `schema_version` ou revisão de dados mudar.
