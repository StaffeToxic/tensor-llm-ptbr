# Contrato — checkpoint comprimido (pasta)

```text
<checkpoint>/
├── config.json              # config original do modelo (transformers)
├── tokenizer*               # arquivos do tokenizer original
├── model.safetensors        # tensores densos restantes (embeddings, norms, lm_head, camadas não comprimidas)
├── mpo_cores.safetensors    # núcleos: chave "<nome_do_modulo>.core.<i>" , i = 0..k-1
├── tnllm.json               # metadados de compressão (abaixo)
└── README.md                # cartão de modelo (US4): origem, licença, método, perda medida
```

`tnllm.json`:

```json
{
  "format_version": 1,
  "tnllm_version": "x.y.z",
  "source": {"id": "TucanoBR/Tucano-160m", "revision": "sha", "license": "apache-2.0"},
  "modules": {
    "model.layers.8.mlp.up_proj": {
      "in_features": 768, "out_features": 3072,
      "in_factors": [8, 8, 12], "out_factors": [12, 16, 16],
      "padding": {"in": 0, "out": 0},
      "bond_dims": [32, 32],
      "bias": false,
      "dtype": "bfloat16"
    }
  },
  "results_ref": "results/tucano160m-ffn-late/mpo-chi32.json"
}
```

Regras:
- O carregador (`tnllm.load_compressed(path)`) constrói o modelo pela `config.json`, troca os módulos
  listados por `MPOLinear` com as formas do `tnllm.json` e carrega os núcleos, **sem baixar os pesos
  densos originais**. Teste: carregar com rede desligada.
- Forma de cada núcleo i: `(r_{i-1}, out_factors[i], in_factors[i], r_i)`, `r_0 = r_k = 1`.
- Publicação bloqueada se `source.license` não estiver na lista permitida (`apache-2.0`, `mit`) (FR-008).
