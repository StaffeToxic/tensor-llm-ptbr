# Contrato — CLI `tnllm`

Saída humana em português no terminal; códigos de saída: 0 sucesso, 2 erro de configuração,
3 recursos insuficientes (FR-010), 4 trava de licença (FR-008), 1 outros.

| Comando | Efeito |
|---|---|
| `tnllm compress <config.yaml> --variant <label> --out <dir>` | aplica a variante e salva o checkpoint (contracts/checkpoint-format.md) |
| `tnllm evaluate <config.yaml> [--variant <label>] [--pilot]` | avalia e grava `results/<name>/<label>.json`; `--pilot` usa os limites de piloto |
| `tnllm heal <config.yaml> --variant <label> --heal <id>` | re-treino curto; grava bloco `heal` no resultado |
| `tnllm run <config.yaml>` | compress + evaluate (+ heal se configurado) para todas as variantes |
| `tnllm report [--check]` | gera `docs/figures/*.svg`, `docs/resultados.md` e o bloco de resultados do README; `--check` falha se algo estiver desatualizado (usado em teste) |
| `tnllm resources` | mostra RAM/VRAM livres e o que cabe |

API Python mínima: `tnllm.compress(model, spec) -> model`, `tnllm.save_compressed(model, path)`,
`tnllm.load_compressed(path) -> model`, `tnllm.MPOLinear`.
