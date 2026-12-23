# Resultados

Este arquivo é gerado automaticamente por `tnllm report` a partir dos JSONs versionados em `results/`. Não edite à mão.

## tucano160m

- **Modelo**: `TucanoBR/Tucano-160m` (revisão `6331cbef9933c05d8d0c8ae5ee23ed2570f06571`, licença `apache-2.0`, dtype `bfloat16`, semente `1234`)
- **Ambiente: GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, CUDA `12.8`, PyTorch `2.9.1+cu128`, commit `758867890e` (`git_dirty: false`).**

![Gráfico de dispersão tamanho versus qualidade para o experimento tucano160m (TucanoBR/Tucano-160m), comparando 10 variantes em memória de pesos (MiB) e qualidade medida.](figures/tucano160m-size-quality.svg)

*Tamanho × qualidade em tucano160m (TucanoBR/Tucano-160m). Observe o compromisso entre memória de pesos (MiB) e qualidade nas 10 variantes avaliadas, incluindo MPO e baselines no mesmo gráfico.*

| Variante | Tipo | Pesos (MiB) | Razão vs. denso | Perplexidade ↓ | FaQuAD-NLI F1 ↑ | Decode (tok/s) ↑ | Pico VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `dense` | dense | 309.8 | 1.00× | 18.89 | 0.440 | 99.8 ± 1.6 | 641 |
| `mpo-chi64` | mpo | 268.2 | 1.16× | 227.01 | 0.444 | 43.8 ± 5.8 | 1207 |
| `mpo-chi64-healed` | mpo + healing | 268.2 | 1.16× | 57.66 | 0.247 | 89.8 ± 3.6 | 1204 |
| `mpo-chi32` | mpo | 259.0 | 1.20× | 243.37 | 0.424 | 78.5 ± 2.6 | 838 |
| `mpo-chi32-healed` | mpo + healing | 259.0 | 1.20× | 65.21 | 0.479 | 92.3 ± 3.5 | 835 |
| `svd-flat-chi32` | svd_flat | 259.0 | 1.20× | 212.47 | 0.394 | 113.1 ± 4.4 | 591 |
| `mpo-chi16` | mpo | 256.6 | 1.21× | 244.12 | 0.431 | 73.7 ± 11.2 | 655 |
| `mpo-chi16-healed` | mpo + healing | 256.6 | 1.21× | 84.92 | 0.242 | 92.1 ± 1.1 | 653 |
| `int8` | int8 | 202.2 | 1.53× | 19.32 | 0.440 | 28.6 ± 2.0 | 524 |
| `nf4` | nf4 | 149.6 | 2.07× | 21.29 | 0.442 | 19.4 ± 12.9 | 473 |

### Re-treino curto (healing)

| Variante | Tokens | Minutos | Pico VRAM (MB) | Perplexidade antes → depois | Revisão do dataset |
|---|---:|---:|---:|---|---|
| `mpo-chi64-healed` | 200192 | 2.3 | 767 | 227.01 → 57.65 | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` |
| `mpo-chi32-healed` | 200192 | 1.2 | 545 | 243.37 → 65.20 | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` |
| `mpo-chi16-healed` | 200192 | 0.9 | 443 | 244.12 → 84.92 | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` |

### Campos não medidos (`missing`)

- `mpo-chi64-healed` / `memory.compress_peak_vram_mb`: not measured separately by tnllm heal
- `mpo-chi32-healed` / `memory.compress_peak_vram_mb`: not measured separately by tnllm heal
- `mpo-chi16-healed` / `memory.compress_peak_vram_mb`: not measured separately by tnllm heal

## tucano160m-pilot

- **Modelo**: `TucanoBR/Tucano-160m` (revisão `6331cbef9933c05d8d0c8ae5ee23ed2570f06571`, licença `apache-2.0`, dtype `bfloat16`, semente `1234`)
- **Ambiente: GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, CUDA `12.8`, PyTorch `2.9.1+cu128`, commit `3edee3831d` (`git_dirty: false`).**

![Gráfico de dispersão tamanho versus qualidade para o experimento tucano160m-pilot (TucanoBR/Tucano-160m), comparando 7 variantes em memória de pesos (MiB) e qualidade medida.](figures/tucano160m-pilot-size-quality.svg)

*Tamanho × qualidade em tucano160m-pilot (TucanoBR/Tucano-160m). Observe o compromisso entre memória de pesos (MiB) e qualidade nas 7 variantes avaliadas, incluindo MPO e baselines no mesmo gráfico.*

| Variante | Tipo | Pesos (MiB) | Razão vs. denso | Perplexidade ↓ | FaQuAD-NLI F1 ↑ | Decode (tok/s) ↑ | Pico VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `dense` | dense | 309.8 | 1.00× | 23.76 | 0.429 | 112.5 ± 2.4 | 641 |
| `mpo-chi64` | mpo | 268.2 | 1.16× | 295.21 | 0.269 | 83.9 ± 3.0 | 1206 |
| `mpo-chi32` | mpo | 259.0 | 1.20× | 317.72 | 0.227 | 84.0 ± 1.6 | 837 |
| `svd-flat-chi32` | svd_flat | 259.0 | 1.20× | 275.50 | — | 123.2 ± 0.3 | 589 |
| `mpo-chi16` | mpo | 256.6 | 1.21× | 317.94 | 0.227 | 85.6 ± 3.7 | 654 |
| `int8` | int8 | 202.2 | 1.53× | 24.39 | 0.429 | 50.1 ± 0.9 | 524 |
| `nf4` | nf4 | 149.6 | 2.07× | 26.89 | 0.429 | 61.7 ± 1.8 | 474 |

### Campos não medidos (`missing`)

- `svd-flat-chi32` / `quality.harness`: harness unavailable: 429, message='Too Many Requests', url='https://huggingface.co/datasets/ruanchaves/faquad-nli/raw/main/spans.csv'
