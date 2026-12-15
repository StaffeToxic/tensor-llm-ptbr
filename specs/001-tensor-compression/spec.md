# Feature Specification: Compressão de LLMs em português com redes tensoriais

**Feature Branch**: `001-tensor-compression`

**Created**: 2026-12-15

**Status**: Draft — aguarda pesquisa da Fase 0 (`research/R3*`)

**Input**: User description: "Biblioteca open source que comprime modelos de linguagem abertos em
português usando redes tensoriais de inspiração quântica (MPO / tensor train, na linha do CompactifAI),
medindo tamanho, velocidade e qualidade antes e depois, com comparação honesta contra quantização, SVD de
baixo posto e poda. Publicar pacote pip, modelos comprimidos no Hugging Face e relatório reproduzível."

## Contexto

Redes tensoriais são a matemática usada na física para representar estados quânticos de muitas
partículas de forma compacta. A mesma técnica fatora as grandes matrizes de pesos de um modelo de
linguagem em cadeias de tensores pequenos (MPO), controlando a perda pela dimensão de ligação. A
Multiverse Computing mostrou o método (CompactifAI, arXiv 2401.14109), mas não abriu o código. Não há,
até onde a pesquisa mostrou, uma implementação aberta, medida e comparada com os baselines, nem aplicação
a modelos em português (a confirmar em `research/R3a`).

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Comprimir um modelo com rede tensorial (Priority: P1)

O pesquisador escolhe um modelo aberto, as camadas a comprimir e a dimensão de ligação. A biblioteca
substitui as matrizes de pesos escolhidas por MPOs, salva o modelo comprimido e o carrega de volta para
gerar texto como um modelo comum.

**Why this priority**: é o núcleo técnico; sem ela não há nada a medir nem publicar.

**Independent Test**: comprimir um modelo pequeno, conferir que o número de parâmetros caiu como
calculado, que com dimensão de ligação máxima a reconstrução reproduz os pesos dentro da tolerância, e
que o modelo salvo recarrega e gera texto.

**Acceptance Scenarios**:

1. **Given** uma matriz de pesos e a dimensão de ligação máxima, **When** é decomposta e reconstruída,
   **Then** o erro relativo fica abaixo da tolerância numérica definida no plano.
2. **Given** um modelo e uma configuração de compressão, **When** a compressão roda, **Then** o relatório
   informa parâmetros e memória antes e depois, por camada e no total.
3. **Given** um modelo comprimido salvo, **When** é carregado, **Then** gera texto com a mesma interface do
   modelo original.
4. **Given** memória insuficiente para a configuração, **When** a compressão começa, **Then** falha logo com
   mensagem clara, sem travar a máquina.

---

### User Story 2 - Medir qualidade, tamanho e velocidade contra baselines (Priority: P1)

O pesquisador roda uma avaliação padronizada em português que compara o modelo original, o comprimido por
rede tensorial e os baselines (quantização, SVD de baixo posto, poda) com orçamento de tamanho
comparável, e produz uma tabela e um gráfico tamanho × qualidade.

**Why this priority**: é o que transforma a compressão em resultado defensável; sem comparação honesta o
projeto não tem valor.

**Independent Test**: rodar a avaliação mínima num modelo pequeno com dois níveis de compressão e um
baseline, e conferir que a tabela traz todas as métricas com versões, sementes e hardware registrados.

**Acceptance Scenarios**:

1. **Given** um modelo e suas variantes, **When** a avaliação roda, **Then** cada variante tem
   perplexidade em português, acurácia nas tarefas escolhidas, memória de pesos, pico de VRAM e tokens por
   segundo.
2. **Given** os resultados, **When** o relatório é gerado, **Then** inclui o gráfico tamanho × qualidade
   com todas as variantes, inclusive as que ficaram piores que os baselines.
3. **Given** um resultado publicado, **When** alguém roda o comando documentado com a mesma configuração,
   **Then** obtém os mesmos números dentro da variação declarada.

---

### User Story 3 - Recuperar qualidade com re-treino curto ("healing") (Priority: P2)

Após comprimir, o pesquisador roda um re-treino curto em texto em português para recuperar parte da
qualidade perdida, dentro do limite de memória da máquina ou de um notebook gratuito na nuvem.

**Why this priority**: o método original depende disso para chegar a perdas pequenas; sem ele a
comparação fica injusta com o próprio método, mas a US1 e a US2 já entregam valor sem ele.

**Independent Test**: comprimir um modelo pequeno, medir, rodar o re-treino com orçamento fixo e conferir
que a perplexidade melhora e que o custo (tempo, VRAM, dados usados) fica registrado.

**Acceptance Scenarios**:

1. **Given** um modelo comprimido, **When** o re-treino roda com orçamento fixo, **Then** o relatório mostra
   qualidade antes e depois e o custo do re-treino.
2. **Given** um corpus de re-treino, **When** é usado, **Then** a licença e a origem ficam registradas e ele
   não se sobrepõe aos dados de avaliação.

---

### User Story 4 - Publicar pacote, modelos e relatório (Priority: P3)

O mantenedor publica a biblioteca como pacote instalável, os modelos comprimidos permitidos pela licença
no Hugging Face com cartão de modelo, e um relatório com os resultados.

**Why this priority**: é a vitrine pública; depende das anteriores.

**Independent Test**: instalar o pacote num ambiente limpo e rodar o exemplo do README; conferir que cada
modelo publicado tem cartão com origem, licença, método e perda medida.

**Acceptance Scenarios**:

1. **Given** um ambiente limpo, **When** o pacote é instalado, **Then** o exemplo do README comprime e avalia
   um modelo pequeno sem passos extras.
2. **Given** um modelo cuja licença não permite derivados, **When** a publicação é tentada, **Then** ela é
   bloqueada com o motivo.

### Edge Cases

- Camadas que não são lineares densas (embeddings, normalização, cabeça de saída): ficam fora da
  compressão por padrão, e o relatório diz quais foram comprimidas.
- Dimensões de matriz que não fatoram bem em produtos de fatores pequenos: o plano define a regra
  (preenchimento ou fatoração alternativa) e o relatório registra.
- Modelo que não cabe na VRAM inteiro: compressão camada a camada, com o pico de memória registrado.
- Avaliação cujo conjunto de dados ficou indisponível ou mudou de versão: a versão fica registrada e a
  série é marcada como não comparável.
- Variação entre execuções (não determinismo da GPU): é medida e publicada.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: A biblioteca MUST decompor matrizes de pesos lineares de um modelo decoder-only em MPO com
  dimensão de ligação configurável por camada ou global.
- **FR-002**: A biblioteca MUST salvar e carregar modelos comprimidos, mantendo a interface de geração do
  modelo original.
- **FR-003**: A biblioteca MUST relatar parâmetros e memória antes e depois, por camada e no total.
- **FR-004**: O sistema MUST avaliar, com o mesmo procedimento, o modelo original, as variantes por rede
  tensorial e os baselines escolhidos na pesquisa.
- **FR-005**: Cada resultado MUST registrar versão do modelo, versão dos dados, sementes, hardware, versões
  de bibliotecas, pico de VRAM e RAM.
- **FR-006**: O sistema MUST gerar tabela e gráfico tamanho × qualidade com todas as variantes.
- **FR-007**: O sistema MUST oferecer re-treino curto opcional com orçamento configurável e registro de
  custo e dados usados.
- **FR-008**: O sistema MUST bloquear a publicação de modelo cuja licença de origem não permita derivados.
- **FR-009**: Experimentos MUST ser descritos por arquivos de configuração versionados e rodar com um
  comando documentado.
- **FR-010**: O sistema MUST falhar cedo e de forma clara quando a memória disponível não basta.
- **FR-011**: Dados de avaliação MUST NOT ser usados no re-treino.

### Key Entities

- **Modelo-fonte**: identificador e revisão, licença, tamanho, arquitetura.
- **Configuração de compressão**: camadas-alvo, dimensão de ligação, regra de fatoração, re-treino opcional.
- **Variante**: resultado de aplicar um método (rede tensorial ou baseline) a um modelo-fonte.
- **Avaliação**: conjunto de tarefas e métricas com versões; resultado por variante.
- **Relatório**: tabela, gráfico e ambiente de execução, gerados a partir dos resultados versionados.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Com dimensão de ligação máxima, a reconstrução reproduz os pesos com erro relativo abaixo da
  tolerância definida no plano em 100% das camadas testadas; o teste reprova quando um fator é corrompido.
- **SC-002**: Ao menos 2 modelos em português comprimidos em ao menos 3 níveis, cada um avaliado contra os
  baselines escolhidos, com tabela e gráfico publicados.
- **SC-003**: Ao menos uma configuração reduz a memória dos pesos em 2× ou mais; a perda de qualidade dela,
  qualquer que seja, é publicada junto com a dos baselines no mesmo tamanho.
- **SC-004**: Qualquer tabela publicada é reproduzida com um comando, dentro da variação declarada.
- **SC-005**: O exemplo do README roda do zero, num ambiente limpo, na máquina-alvo (GPU de 8 GB) em menos
  de 30 minutos.
- **SC-006**: 100% dos modelos publicados têm cartão com origem, licença, método e perda medida.

## Assumptions

- Modelos-alvo, conjunto de avaliação, baselines e bibliotecas vêm da pesquisa da Fase 0 (`research/R3*`);
  decisões finais em `research.md`.
- Máquina-alvo: Windows 11, RTX 4060 Laptop 8 GB, 15 GB de RAM; experimentos maiores em notebook gratuito
  na nuvem, documentado.
- Não se treina modelo do zero; só compressão e re-treino curto.
- Nome do projeto provisório; repositório público no GitHub do mantenedor quando a spec estiver aprovada.
