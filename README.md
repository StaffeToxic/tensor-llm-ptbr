# tensor-llm-ptbr

O projeto investiga se redes tensoriais reduzem o tamanho de modelos de linguagem em português. Os resultados de compressão ainda serão medidos.

## O problema

As matrizes de pesos de um modelo ocupam memória. Reduzi-las pode facilitar o uso numa GPU de notebook, mas também pode afetar a capacidade do modelo de prever e gerar texto.

## A ideia

Uma técnica usada para descrever sistemas quânticos permite representar uma matriz grande como uma cadeia de pequenos blocos de números. A mesma matemática pode ser aplicada aos pesos de um modelo.

## Como funciona

O método planejado divide matrizes de pesos em núcleos conectados. O parâmetro χ limita a dimensão das ligações entre os núcleos e controla quanta informação eles podem compartilhar. Os [dois diagramas do guia de conceitos](docs/conceitos.md) mostram a decomposição e o fluxo experimental.

## Resultados

<!-- results:start -->
As medições de tamanho, qualidade e velocidade serão inseridas aqui após os experimentos.
<!-- results:end -->

## Como usar e reproduzir

Em Windows x64 ou Linux x86-64, use o uv com Python 3.12 para instalar as dependências fixadas e consultar a memória disponível.

```sh
uv sync --locked
uv run tnllm resources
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
