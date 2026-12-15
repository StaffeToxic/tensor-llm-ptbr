# Redes tensoriais para compressão de modelos

Modelos de linguagem guardam muitos números chamados pesos. Uma parte deles fica em matrizes, que são tabelas de números. Uma rede tensorial descreve uma tabela grande em termos de blocos menores, chamados núcleos. Cada núcleo pode ter mais de dois índices, por isso é chamado de tensor.

Uma MPO organiza esses núcleos em cadeia. O símbolo χ indica quantos valores uma ligação entre núcleos pode representar. Diminuir χ pode reduzir o armazenamento e introduzir um erro de aproximação.

```mermaid
flowchart LR
    accTitle: Representação de uma matriz por uma cadeia de núcleos
    accDescr: Uma matriz de pesos é decomposta em três núcleos ligados por índices de dimensão limitada por qui.
    W["Matriz de pesos"] --> A["Núcleo 1"]
    A ---|"χ"| B["Núcleo 2"]
    B ---|"χ"| C["Núcleo 3"]
```

*Decomposição em MPO. Observe que χ aparece nas ligações entre núcleos.*

A avaliação compara o modelo comprimido ao original e a outras formas de reduzir os pesos. O re-treino curto, chamado de *healing*, ajusta os pesos comprimidos para tentar recuperar qualidade.

```mermaid
flowchart LR
    accTitle: Fluxo do experimento de compressão
    accDescr: O modelo passa por compressão, re-treino opcional e avaliação antes da publicação.
    M["Modelo de origem"] --> C["Compressão"]
    C --> H["Re-treino opcional"]
    H --> E["Avaliação"]
    E --> P["Publicação"]
```

*Fluxo previsto. Observe que a avaliação vem antes da publicação dos resultados e dos modelos permitidos pela licença.*
