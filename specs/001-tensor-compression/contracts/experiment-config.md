# Contrato — configuração de experimento (`configs/*.yaml`)

`schema_version: 1`. Arquivo YAML UTF-8. Campos desconhecidos são erro (validação estrita).

```yaml
schema_version: 1
name: tucano160m-ffn-late            # único; vira a pasta results/<name>/
seed: 1234
model:
  id: TucanoBR/Tucano-160m           # Hugging Face id
  revision: <commit sha>             # obrigatório: fixa a versão
  license: apache-2.0                # conferido na pesquisa; usado pela trava de publicação
  dtype: bfloat16                    # bfloat16 | float16 | float32
variants:                            # cada item gera uma variante avaliada
  - kind: dense                      # referência
  - kind: mpo
    targets:                         # padrões de nome de módulo (fnmatch) a comprimir
      - "model.layers.[8-11].mlp.*_proj"
    bond_dim: 32                     # χ; inteiro ou mapa {padrão: χ}
    factors: 3                       # nº de fatores por dimensão
    heal: null                       # ou referência a um bloco heal abaixo
    quantize_remaining: none         # none | nf4 (variante combinada, D4)
  - kind: int8                       # bitsandbytes LLM.int8
  - kind: nf4                        # bitsandbytes 4-bit NF4
  - kind: svd_flat
    match_bytes_of: mpo[0]           # posto escolhido para igualar bytes (±2%)
evaluation:
  perplexity:
    dataset: wikimedia/wikipedia
    config: 20231101.pt
    revision: <commit sha>
    split_rule: "hash(title) % 10 == 0"   # avaliação; healing usa o complemento
    max_tokens: 50000
    context: 1024
    stride: 512
  harness:
    repo_commit: <sha do lm-evaluation-harness-pt>
    tasks: [faquad_nli]
    limit: null                      # null = split completo; inteiro para piloto
  speed:
    context: 512
    new_tokens: 128
    warmup: 3
    repeats: 10
heal:
  - id: short
    tokens: 2000000
    seq_len: 512
    lr: 1.0e-4
    max_minutes: 120
resources:
  min_free_ram_mb: 1500
  min_free_vram_mb: 2000
```

Regras:
- `revision` de modelo e dados é obrigatório; sem ele a execução falha (Princípio IV).
- Se `resources` não for atendido, a execução aborta antes de carregar o modelo (FR-010).
- `split_rule` garante dados de healing disjuntos da avaliação (FR-011); o teste de contrato confere
  interseção vazia por hash.
