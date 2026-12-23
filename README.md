# tensor-llm-ptbr

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Status: em desenvolvimento](https://img.shields.io/badge/status-em_desenvolvimento-orange)

**Dá para encolher um modelo de linguagem em português com a matemática usada para descrever sistemas quânticos, sem perder qualidade?** O projeto compara redes tensoriais com quantização e SVD de baixo posto.

> [!NOTE]
> Pesquisa em andamento: ainda não há resultados de compressão publicados. Use **Watch → Custom → Releases** para ser avisado quando saírem.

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

<!-- results:start -->
As medições de tamanho, qualidade e velocidade serão inseridas aqui após os experimentos.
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

A disponibilidade de memória varia com a carga da máquina. A relação entre tamanho, qualidade e velocidade será medida no Tucano, com comparações contra quantização e SVD de baixo posto.

## Como citar

Oliveira, Anthony. *tensor-llm-ptbr*. Cite a revisão Git utilizada.

## Licença

O código usa a [licença MIT](LICENSE). Derivados seguem as licenças dos modelos de origem.

## English summary

This project studies tensor-network compression for Portuguese language models. The current setup provides a memory check and a reproducible Python environment. Compression and evaluation results are pending.
