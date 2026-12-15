# R4 — Projetos de computação quântica aplicada

Pesquisa em 15/12/2026. As notas de 1–5 em novidade, viabilidade e currículo são julgamentos de projeto. Nenhum circuito foi executado na pesquisa. Cruzei buscas na web, arXiv e GitHub com consultas à API de busca de repositórios do GitHub. As oito consultas com termos combinados retornaram zero repositórios. Isso delimita a busca por metadados, e a ausência de equivalente público permanece **UNVERIFIED** em cada caso. [Busca QNLP](https://github.com/search?q=lambeq+portuguese&type=repositories) · [Cerrado](https://github.com/search?q=MapBiomas+quantum&type=repositories) · [ONS](https://github.com/search?q=quantum+reservoir+ONS&type=repositories) · [B3](https://github.com/search?q=QCBM+B3&type=repositories)

O plano de execução assume circuitos pequenos no simulador local em CPU, sem depender da GPU ou de sessões longas. O Open Plan anuncia até 10 minutos de uso de QPU por janela móvel de 28 dias, sujeito à conta e ao serviço. Acesso, fila, duração e compatibilidade de circuitos no backend escolhido ficam **UNVERIFIED**. Treinar no simulador e reservar a QPU para demonstrações pareadas, com circuitos transpileados, shots e critérios de seleção publicados. [Qiskit Aer](https://github.com/Qiskit/qiskit-aer) · [IBM Open Plan](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview)

## 1. QNLP composicional para frases em português brasileiro

- Uma gramática controlada transforma frases curtas em diagramas que representam a composição de sujeito, verbo, objeto e negação.
- O diagrama vira um circuito que é treinado para classificar pares com relações semânticas controladas.
- O teste separa famílias de construções e léxico, e mede quanto trocar o diagrama ou embaralhar as palavras afeta o resultado.

**Três precedentes próximos.** [Quantum NLP models on Natural Language Inference](https://arxiv.org/abs/2510.15972) usa lambeq/DisCoCat em pares para similaridade e inferência. [Grammar-aware sentence classification on quantum computers](https://arxiv.org/abs/2012.03756) demonstra classificação gramatical em hardware. [Quantum Compositional NLP for Arabic](https://arxiv.org/abs/2607.14100) é precedente de adaptação composicional a outro idioma, incluindo gramática e morfologia.

**Parser e pesquisa em português.** O lambeq inclui Bobcat, documenta integração com depccg e oferece conversão de árvores CCG/CCGBank em diagramas. O depccg distribui caminhos para inglês e japonês. O Bosque tem anotações Universal Dependencies em português, em formato diferente de CCG. Um parser amplo PT-BR pronto para lambeq, conversor UD→CCG validado para português ou treebank CCG reutilizável com licença clara **UNVERIFIED**. A existência de QNLP em português em sentido amplo está confirmada por estudo de anonimização de notas clínicas com arquitetura híbrida, sem estabelecer precedente de DisCoCat ou DisCoCirc para português. A publicação ou repositório que cubra especificamente QNLP composicional em PT-BR permanece **UNVERIFIED**. DisCoCirc já tem ferramentas públicas e introduziria um escopo de texto além da sentença. [Parsing lambeq](https://docs.quantinuum.com/lambeq/guide/parsing.html) · [depccg](https://github.com/masashi-y/depccg) · [UD Bosque](https://universaldependencies.org/treebanks/pt_bosque/) · [Artigo em domínio clínico](https://www.jmir.org/2026/1/e91513/) · [DisCoCirc](https://github.com/Quantinuum/text_to_discocirc)

**Novidade proposta.** Microgramática brasileira inspecionável, pares mínimos de negação e inversão de papéis, teste fora das famílias vistas, e relatório de cobertura do parser. A extensão é complementar ao portfólio de PLN em português e funciona como projeto independente de compressão de LLM. A originalidade está na combinação do benchmark linguístico com os diagramas e experimentos publicados. [Inferência QNLP](https://arxiv.org/abs/2510.15972) · [lambeq](https://github.com/Quantinuum/lambeq)

**MVP em quatro semanas.** Sem. 1: quatro construções controladas, léxico, validação manual dos rótulos e orçamento de qubits. Sem. 2: 120–200 pares próprios, circuito por par com parâmetros compartilhados e dados separados por famílias de paráfrase. Sem. 3: comparar TF-IDF/logística, baseline clássico composicional com o mesmo sinal gramatical e circuito com estrutura embaralhada; medir acurácia balanceada, cobertura e recursos. Sem. 4: página e resultados reproduzíveis. ASSIN2 é uma extensão exploratória, reportando cobertura e viés de seleção se apenas frases analisáveis entrarem. [lambeq](https://github.com/Quantinuum/lambeq) · [ASSIN2](https://huggingface.co/datasets/nilc-nlp/assin2)

**Execução e dados.** Propor 4–8 qubits no simulador CPU, verificando qubits auxiliares e eventual pós-seleção após compilação. Treinar por statevector e testar com shots; em IBM, 4–8 circuitos congelados escolhidos antes de ver resultados, com pós-seleção e denominador explícitos. Se a conversão não preservar o significado ou o circuito exceder o orçamento, restringir o hardware a uma família da gramática. Corpus próprio proposto em CC BY 4.0. Bosque em CC BY-SA 4.0 se usado como referência ou para reuso conforme os termos. ASSIN2 tem licença marcada como unknown; autorização de redistribuição **UNVERIFIED**. [Bosque](https://universaldependencies.org/treebanks/pt_bosque/) · [ASSIN2](https://huggingface.co/datasets/nilc-nlp/assin2) · [Conversor pytket–Qiskit](https://github.com/Quantinuum/pytket-qiskit)

**Página para leigos, três figuras.** (1) Frases “Ana ajuda Bia” e “Bia ajuda Ana”, com papéis coloridos e rótulo do par; sim, SVG gerado de uma estrutura de dados. (2) Diagrama gramatical, seguido do circuito equivalente com as mesmas cores; sim, renderizadores de diagramas e de circuitos. (3) Acurácia e cobertura por construção, com barras de incerteza; sim, gráfico a partir das métricas. [lambeq](https://github.com/Quantinuum/lambeq) · [Visualização Qiskit](https://qiskit.qotlabs.org/docs/guides/visualize-circuits)

**Notas:** novidade **5**, viabilidade **3**, currículo **5**.

## 2. Kernel quântico para cobertura do solo no Cerrado

- Usar dois tipos de cobertura em recortes do Cerrado rotulados pelo MapBiomas e descritos por atributos espectrais Sentinel-2.
- Calcular similaridades com circuitos de sobreposição e treinar um classificador de kernel.
- Testar em blocos geográficos retidos, com o mesmo conjunto de atributos dos baselines clássicos.

**Três precedentes próximos.** [Satellite image classification with neural quantum kernels](https://arxiv.org/abs/2409.20356) já aplica kernels quânticos a classificação de imagens de satélite. [ESA QNN4EO](https://github.com/ESA-PhiLab/QNN4EO) oferece experimentos de aprendizado quântico em observação da Terra. [MapBiomas Cerrado](https://github.com/mapbiomas/brazil-cerrado) publica o pipeline de mapeamento do bioma. A busca cruzou MapBiomas, Cerrado, Sentinel, land cover, quantum kernel e Qiskit. Equivalente público juntando esse bioma, rótulos, circuitos e validação espacial por blocos **UNVERIFIED**.

**Novidade proposta.** Conjunto pequeno mas auditável de atributos e geometrias, blocos fixados e ablação de vazamento comparando split aleatório com split espacial, em protocolo que hospeda as duas matrizes de kernel. Classe do MapBiomas é rótulo derivado de mapeamento, com erros potenciais e insumos remotamente sensoriados; a tarefa é reprodução de rótulos retidos, sem alegação de verdade de campo. [MapBiomas](https://brasil.mapbiomas.org/faq/?tema=dados) · [blockCV](https://github.com/rvalavi/blockCV)

**MVP em quatro semanas.** Sem. 1: congelar ano, coleção, duas classes e blocos contíguos, excluindo bordas e pixels vizinhos entre treino e teste. Sem. 2: extrair quatro atributos e 100–150 amostras balanceadas, ajustando normalização apenas no treino. Sem. 3: kernel por sobreposição em quatro qubits, SVM linear e RBF ajustados dentro do treino, com mesmo protocolo de seleção; opcionalmente floresta como referência extra. Sem. 4: publicar F1 macro por bloco, dispersão, custo em pares/shots e manifesto dos recortes. [Sentinel-2](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-2) · [Qiskit ML](https://github.com/qiskit-community/qiskit-machine-learning) · [blockCV](https://github.com/rvalavi/blockCV)

**Execução e dados.** Simulador CPU exato e variante com shots. O custo cresce quadraticamente em número de pares de treino. No IBM, testar um painel pré-definido de pares similares/diferentes e comparar fidelidades e incerteza; execução da matriz completa sob a quota **UNVERIFIED**. MapBiomas declara CC BY 4.0 com atribuição e identificação de coleção; Sentinel-2 segue termos Copernicus e atribuição próprios. Artefatos que incluam material de terceiros devem manter a proveniência. [MapBiomas](https://brasil.mapbiomas.org/faq/?tema=dados) · [Termos Copernicus](https://dataspace.copernicus.eu/terms-and-conditions)

**Página, três figuras.** (1) Mapa de recortes com classes, blocos de treino/teste e áreas de exclusão, gerável de GeoTIFF/vetores. (2) Circuito de codificação de dois pixels e explicação da frequência do resultado zero, gerável pelo Qiskit. (3) Desempenho e custo por bloco com intervalos, gerável de tabelas. [Rasterio](https://github.com/rasterio/rasterio) · [Circuitos Qiskit](https://qiskit.qotlabs.org/docs/guides/visualize-circuits)

**Notas:** novidade **4**, viabilidade **4**, currículo **5**.

## 3. Reservatório quântico para carga diária do ONS

- Prever a carga diária do dia seguinte para um subsistema brasileiro com janelas de carga e calendário.
- Codificar cada observação em rotações, usar um circuito fixo como reservatório e treinar só a leitura clássica.
- Comparar erro fora da amostra, custo e degradação com shots diante de um reservatório clássico e modelos simples.

**Três precedentes próximos.** [Quantum Reservoir Computing for Short-Term Power Load Forecasting](https://arxiv.org/abs/2606.12806) é precedente direto, com carga da Espanha/Tetuão e modelos de ruído simulados. [Fujii e Nakajima](https://arxiv.org/abs/1602.08159) propõem QRC com dinâmica quântica. [QuantumReservoirPy](https://github.com/OpenQuantumComputing/quantumreservoirpy) oferece implementação geral pública. A busca combinou reservatório quântico/QRC, previsão elétrica, vazão, Brasil e ONS. Um benchmark aberto equivalente com carga do ONS **UNVERIFIED**.

**Novidade proposta.** Benchmark brasileiro com splits temporais e orçamento explícito, análise de mudança no regime ou revisão do dado, e degradação medida com shots. Fixar carga como série principal; dados hidrológicos do ONS são extensão com outra definição de alvo. [ONS, carga](https://dados.ons.org.br/dataset/carga-energia) · [ONS, hidrologia](https://dados.ons.org.br/dataset/?tags=Hidrologia)

**MVP em quatro semanas.** Sem. 1: um subsistema, período homogêneo pós-março/2021 conforme definição do catálogo, validação e teste em ordem cronológica. Sem. 2: QRC de 4 qubits com janela curta e leitura ridge; comparação com ESN de número semelhante de features observadas, sazonal ingênuo de sete dias e regressão em lags. Sem. 3: comparar MAE, MASE e variabilidade em janelas rolling-origin, limitando número de configurações e contabilizando tempo, observáveis e shots. Sem. 4: demonstrador e ablação sem portas emaranhantes, com sementes pareadas. Calcular features e normalização sem informação futura. [ONS](https://dados.ons.org.br/dataset/carga-energia) · [ReservoirPy](https://github.com/reservoirpy/reservoirpy) · [Precedente elétrico](https://arxiv.org/abs/2606.12806)

**Execução e dados.** Statevector CPU por janela e teste com amostragem no simulador. Na QPU, cada janela pode ser reencodada em um circuito curto com rotações em sequência e leitura no fim; isso é um reservatório com memória dentro da janela, sem supor estado persistente entre jobs. Rodar um subconjunto pré-fixado de janelas e confrontar com versões ideal e ruidosa. O catálogo declara CC BY, com crédito ao ONS e indicação das alterações; versão numérica da licença **UNVERIFIED** no aviso consultado. Fixar versão e data do download. [ONS](https://dados.ons.org.br/dataset/carga-energia) · [IBM](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview)

**Página, três figuras.** (1) Linha de carga com uma janela marcada e previsão do dia seguinte, sim, Matplotlib. (2) Circuito com uma cor por instante e setas da leitura para a regressão, sim, Qiskit mais SVG. (3) Erros em janelas futuras e custo, sim, a partir das métricas. [Matplotlib](https://github.com/matplotlib/matplotlib) · [Qiskit](https://qiskit.qotlabs.org/docs/guides/visualize-circuits)

**Notas:** novidade **3**, viabilidade **5**, currículo **5**.

## 4. Born machine para janelas sintéticas de retornos da B3

- Treinar uma distribuição conjunta discreta para dois ativos e dois dias consecutivos.
- Medir o circuito para obter janelas sintéticas e verificar se preservam marginais e dependência temporal local.
- Comparar contra cópulas, bootstrap de blocos e GAN pequena, em períodos fora do treino.

**Três precedentes próximos.** [Quantum versus Classical Generative Modelling in Finance](https://arxiv.org/abs/2008.00691) compara QCBM com modelagem clássica para ativos correlacionados. [Generative Quantum Learning of Joint Probability Distribution Functions](https://arxiv.org/abs/2109.06315) usa QCBM/QGAN e cópulas em dados históricos de mercado. [Quantum generative modeling for financial time series with temporal correlations](https://arxiv.org/abs/2507.22035) estuda dependência no tempo com QGAN e amostrador de valores esperados. A lacuna específica de um protocolo aberto QCBM com B3 e validação cronológica é **UNVERIFIED**. [Busca GitHub](https://github.com/search?q=Born+machine+Bovespa&type=repositories)

**Novidade proposta.** Publicar avaliação por regimes temporais da B3 com baselines fortes e orçamento comum, distinguindo dependência contemporânea, dependência entre dias e erro de discretização. Com blocos de dois dias, a unidade gerada é a janela; séries longas com memória exigiriam extensão condicional e outro teste. [QCBM em finanças](https://arxiv.org/abs/2008.00691) · [Correlações temporais](https://arxiv.org/abs/2507.22035)

**MVP em quatro semanas.** Sem. 1: fixar dois tickers líquidos, calendário, tratamento documentado de eventos corporativos, períodos e quatro bins por coordenada, com bordas calibradas só no treino. Sem. 2: treinar QCBM de oito qubits no simulador, comparando cópulas gaussiana e t mais bootstrap; acrescentar GAN pequena sob o mesmo número de rodadas e exemplos. Sem. 3: avaliar distância entre distribuições, Spearman contemporâneo/defasado e coexcedência em bins extremos, com incerteza e erro de discretização, sem inferir caudas finas com quatro bins. Sem. 4: gerar painel e publicar protocolo, rastreabilidade e dados permitidos. [Cópula e QCBM](https://arxiv.org/abs/2109.06315) · [Layout B3](https://www.b3.com.br/data/files/65/50/AD/26/29C8B51095EE46B5790D8AA8/HistoricalQuotations_B3.pdf)

**Execução e dados.** Simulador CPU com distribuição exata para treino e leitura por shots depois; QPU só para amostrar uma configuração congelada e comparar frequências. COTAHIST é oficial e publicamente acessível, com preços sem ajuste para proventos. Licença de redistribuição dos arquivos, série ajustada alternativa e direitos específicos dos artefatos derivados **UNVERIFIED**. Publicar referência de obtenção, manifestos e métricas agregadas conforme os termos, em vez de presumir licença aberta. [Cotações históricas B3](https://www.b3.com.br/pt_br/market-data-e-indices/servicos-de-dados/market-data/historico/mercado-a-vista/cotacoes-historicas/)

**Página, três figuras.** (1) Janela de dois ativos com quatro coordenadas e seus bins, sim, gráfico de exemplo. (2) Circuito e mapa de bitstrings para bins, sim, Qiskit e SVG. (3) Mapas de frequências e gráfico de erro para cópula, bootstrap, GAN e QCBM, sim, a partir dos resultados. [Matplotlib](https://github.com/matplotlib/matplotlib) · [Qiskit](https://qiskit.qotlabs.org/docs/guides/visualize-circuits)

**Notas:** novidade **2**, viabilidade **4**, currículo **4**.

## Ranking e recomendação

| Posição | Projeto | Novidade / viabilidade / currículo |
|---|---|---|
| 1 | QNLP composicional em PT-BR | 5 / 3 / 5 |
| 2 | Kernel quântico no Cerrado | 4 / 4 / 5 |
| 3 | Reservatório de carga ONS | 3 / 5 / 5 |
| 4 | QCBM B3 | 2 / 4 / 4 |

**Escolha: QNLP composicional em português brasileiro, com gramática controlada.** A demo explica por que trocar a ordem das palavras muda o papel de cada uma, materializa a diferença em diagramas e permite verificar se a estrutura ajuda fora do conjunto de treino. A novidade potencial está na gramática, no conjunto contrastivo e nas ablações em português. O artigo de inferência com lambeq e o trabalho árabe mostram que a contribuição precisa ser demonstrada nesse recorte específico. [Inferência QNLP](https://arxiv.org/abs/2510.15972) · [QNLP composicional em árabe](https://arxiv.org/abs/2607.14100)

Riscos principais: ausência de parser PT-BR validado, atalhos no corpus sintético, pós-seleção que reduz a amostra e generalização limitada. Fechar a gramática na primeira semana e publicar cobertura e teste por famílias. Se as versões clássicas ganharem ou se a QPU não ficar disponível, ainda há um benchmark reproduzível de composição e custo no simulador. A página deve identificar claramente qual resultado veio do simulador e qual veio do dispositivo. Nenhum candidato pressupõe vantagem quântica. [Grammar-aware QNLP](https://arxiv.org/abs/2012.03756) · [Parsing lambeq](https://docs.quantinuum.com/lambeq/guide/parsing.html) · [IBM Open Plan](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview)
