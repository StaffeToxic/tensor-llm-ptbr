# Contrato — resultado (`results/<experimento>/<variante>.json`)

`schema_version: 1`. Um arquivo por variante. JSON UTF-8, LF, chaves ordenadas. Gerado só por código;
nunca editado à mão. Valor não medido = `null` com entrada em `missing` explicando o motivo.

```json
{
  "schema_version": 1,
  "experiment": "tucano160m-ffn-late",
  "variant": {"kind": "mpo", "label": "mpo-chi32", "params": {"bond_dim": 32, "factors": 3, "targets": ["..."]}},
  "model": {"id": "TucanoBR/Tucano-160m", "revision": "sha", "license": "apache-2.0", "dtype": "bfloat16"},
  "size": {
    "params_total": 0, "params_compressed_layers_before": 0, "params_compressed_layers_after": 0,
    "weight_bytes": 0, "compression_ratio_vs_dense": 0.0,
    "per_layer": [{"name": "model.layers.8.mlp.up_proj", "before": 0, "after": 0, "bond_dim": 32, "padding": [0, 0]}]
  },
  "quality": {
    "perplexity": {"value": 0.0, "tokens": 0, "nll_per_byte": 0.0},
    "harness": {"faquad_nli": {"f1_macro": 0.0, "accuracy": 0.0, "n": 0, "invalid": 0}}
  },
  "speed": {"ttft_ms": {"median": 0.0, "std": 0.0}, "prefill_tok_s": {"median": 0.0, "std": 0.0}, "decode_tok_s": {"median": 0.0, "std": 0.0}},
  "memory": {"peak_vram_mb": 0, "peak_ram_mb": 0, "compress_peak_vram_mb": 0},
  "heal": null,
  "environment": {
    "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU", "driver": "591.86", "cuda": "12.8",
    "python": "3.12.x", "torch": "x.y.z", "transformers": "x.y.z", "bitsandbytes": "x.y.z",
    "tnllm": "x.y.z", "git_commit": "sha", "git_dirty": false, "os": "Windows-11"
  },
  "seed": 1234,
  "started_at": "2026-12-15T00:00:00Z",
  "duration_s": 0.0,
  "missing": {}
}
```

Regras:
- `git_dirty` considera só mudanças em arquivos rastreados **fora** de `results/`, `docs/figures/`,
  `docs/resultados.md` e do bloco gerado do README (saídas do próprio pipeline). `git_dirty: true` invalida o
  resultado para publicação (Princípio III); `tnllm report` recusa.
- `heal`, quando presente: `{tokens, seq_len, minutes, peak_vram_mb, dataset_revision, perplexity_before, perplexity_after}`.
- Mudança de significado de campo = `schema_version` MAJOR (Princípio IV).
