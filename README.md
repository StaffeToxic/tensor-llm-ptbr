# tensor-llm-ptbr

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Dá para encolher um modelo de linguagem em português com a matemática usada para descrever sistemas quânticos, sem perder qualidade?**

O projeto investiga se redes tensoriais reduzem o tamanho de modelos de linguagem em português. No primeiro experimento completo, com o Tucano-160m, a resposta é negativa: a quantização reduziu mais o modelo e preservou muito melhor a perplexidade.

## O problema

As matrizes de pesos de um modelo ocupam memória. Reduzi-las pode facilitar o uso numa GPU de notebook, mas também pode afetar a capacidade do modelo de prever e gerar texto.

## A ideia

Uma técnica usada para descrever sistemas quânticos permite representar uma matriz grande como uma cadeia de pequenos blocos de números. A mesma matemática pode ser aplicada aos pesos de um modelo.

## Como funciona

O método planejado divide matrizes de pesos em núcleos conectados. O parâmetro χ limita a dimensão das ligações entre os núcleos e controla quanta informação eles podem compartilhar.

```mermaid
flowchart LR
    accTitle: Representação de uma matriz por uma cadeia de núcleos
    accDescr: Uma matriz de pesos é decomposta em três núcleos ligados por índices de dimensão limitada por qui.
    W["Matriz de pesos"] --> A["Núcleo 1"]
    A ---|"χ"| B["Núcleo 2"]
    B ---|"χ"| C["Núcleo 3"]
```

*Decomposição em MPO. Observe que χ aparece nas ligações entre núcleos.*

```mermaid
flowchart LR
    accTitle: Fluxo do experimento de compressão
    accDescr: O modelo passa por compressão, re-treino opcional e avaliação antes da publicação.
    M["Modelo de origem"] --> C["Compressão"]
    C --> H["Re-treino opcional"]
    H --> E["Avaliação"]
    E --> P["Publicação"]
```

*Fluxo previsto. A avaliação mede o efeito da compressão e do re-treino antes da publicação.*

O [guia de conceitos](docs/conceitos.md) explica os núcleos e o re-treino.

## Resultados

- **Quantização venceu.** `int8` reduz os pesos 1,53× com perplexidade 19,3, contra 18,9 do modelo original. `nf4` chega a 2,07× com 21,3. O melhor MPO reduz 1,16× e fica em 57,7.
- **Com praticamente o mesmo número de parâmetros, a SVD simples perdeu menos que o MPO.** Em χ=32, sem re-treino, a perplexidade foi 212 na SVD e 243 no MPO.
- **O re-treino curto ajuda, mas não basta.** Com cerca de 200 mil tokens, a perplexidade do MPO caiu de 227–244 para 58–85. A SVD não foi re-treinada, então essa comparação está em aberto.
- **O ganho de tamanho é limitado pela cobertura.** As camadas decompostas somam 28,3 milhões dos 162,4 milhões de parâmetros. Em χ=32 elas encolhem 16,8×, mas o modelo inteiro só 1,20×.
- **O FaQuAD-NLI não separa as variantes.** O F1 do modelo original (0,440) é igual ao de responder sempre a classe majoritária (510 de 650 exemplos). As diferenças nessa coluna não indicam qualidade.

A velocidade serve só como referência: as variantes rodaram em momentos diferentes, com carga variável na máquina. O MPO χ=64 aparece com 44 e 90 tok/s antes e depois do re-treino, embora a arquitetura seja a mesma.

<!-- results:start -->
### tucano160m

![Gráfico de dispersão tamanho versus qualidade para o experimento tucano160m (TucanoBR/Tucano-160m), comparando 10 variantes em memória de pesos (MiB) e qualidade medida.](docs/figures/tucano160m-size-quality.svg)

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

Ambiente: GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, CUDA `12.8`, PyTorch `2.9.1+cu128`, commit `758867890e` (`git_dirty: false`).

### tucano160m-pilot

![Gráfico de dispersão tamanho versus qualidade para o experimento tucano160m-pilot (TucanoBR/Tucano-160m), comparando 7 variantes em memória de pesos (MiB) e qualidade medida.](docs/figures/tucano160m-pilot-size-quality.svg)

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

Ambiente: GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, CUDA `12.8`, PyTorch `2.9.1+cu128`, commit `3edee3831d` (`git_dirty: false`).

Detalhes completos por experimento e ambiente em [docs/resultados.md](docs/resultados.md).
<!-- results:end -->

## Como usar e reproduzir

Em Windows x64 ou Linux x86-64, use o uv com Python 3.12 para instalar as dependências fixadas, consultar a memória disponível e regenerar figuras e tabelas a partir dos resultados versionados em `results/`.

```sh
uv sync --locked
uv run tnllm resources
uv run tnllm report --check
uv run pytest
```

## Limites

A disponibilidade de memória varia com a carga da máquina. Os resultados cobrem um modelo pequeno, uma semente e uma única escolha de camadas. Não mostram o que aconteceria em modelos maiores, com outras camadas ou com mais re-treino. O Tucano-630m ainda não foi medido.

## Como citar

Oliveira, Anthony. *tensor-llm-ptbr*. Cite a revisão Git utilizada.

## Licença

O código usa a [licença MIT](LICENSE). Derivados seguem as licenças dos modelos de origem.

## English summary

This project studies tensor-network compression for Portuguese language models. The first full experiment, on Tucano-160m, is a negative result: int8 quantization shrinks the weights 1.53× with perplexity 19.3 (18.9 for the original), while the best tensor-network variant reaches 1.16× with 57.7 after a short retraining. FaQuAD-NLI is not informative here, since the original model scores the same as always predicting the majority class.
