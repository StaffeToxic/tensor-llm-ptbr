# R2 — Oito projetos de computação quântica para portfólio

Pesquisa em 15/12/2026. As propostas são projetos independentes e executam circuitos. Busquei no GitHub e no arXiv pelas combinações de técnica, aplicação e artefato abaixo. As notas de novidade, viabilidade e currículo vão de 1 a 5 e são avaliações de escopo, sem execução de benchmark. Nas propostas com sobreposição direta, sinalizo o precedente; nas demais, a ausência de equivalente público é **UNVERIFIED**. O simulador local é o ambiente de referência. O acesso gratuito IBM Open Plan depende de conta, quota e disponibilidade; os MVPs que usam hardware guardam os resultados brutos para reprodução da análise local. [IBM Open Plan](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview) · [Qiskit Aer](https://github.com/Qiskit/qiskit-aer)

## 1. Contratos de comportamento para circuitos dinâmicos Qiskit

- **Descrição:** Definir casos de teste para circuitos que medem, resetam e aplicam operações condicionais.
- Registrar probabilidades conjuntas dos bits intermediários e finais e localizar a primeira asserção violada.
- Entregar uma ferramenta de CI com exemplos de teleporte, reset ativo e paridade, usando resultados exatos para circuitos pequenos.
- **Execução e MVP (~4 semanas):** 2–5 qubits em Aer, 10 casos fixos, oráculo clássico por ramos, marginais e contratos por ramo. Incluir mutações artesanais, como trocar o bit de controle ou deslocar a medição. Em modo amostrado, derivar tolerância do número de shots e declarar quando o sensor de regressão fica inconclusivo. Hardware opcional. [Circuitos dinâmicos IBM](https://quantum.cloud.ibm.com/docs/en/guides/classical-feedforward-and-control-flow)
- **Busca e três próximos:** GitHub: “Qiskit dynamic circuit regression measurement reset”; arXiv: “equivalence checking dynamic quantum circuits”. [MQT QCEC](https://github.com/munich-quantum-toolkit/qcec) verifica equivalência; [Equivalence Checking of Dynamic Quantum Circuits](https://arxiv.org/abs/2106.01658) formaliza a semântica; [Tractable Bridge](https://arxiv.org/abs/2511.22523) aproxima equivalência unitária e híbrida. A combinação específica de contratos por ramo, relatório CI e corpus de regressões **UNVERIFIED** como lacuna.
- **Notas (novidade / laptop / currículo):** **4 / 5 / 5**. O mérito depende de diagnósticos e casos que exercitem comportamento observável distinto.

## 2. Queda de qualidade da mitigação de leitura com a idade da calibração

- **Descrição:** Medir quanto erro volta quando a matriz de mitigação é reutilizada depois da calibração.
- Executar estados-base e estados GHZ conhecidos nos mesmos qubits físicos, com medições agrupadas por sessão temporal.
- Publicar curvas de erro versus idade e custo de shots, com resultados brutos e parâmetros de cada rodada.
- **Execução e MVP (~4 semanas):** 2–4 qubits. Aer com drift injetado como controle; no IBM, blocos com calibração recente, reutilizada e contagens sem correção. Três janelas pequenas em dias diferentes, se a quota permitir. Comparar erro absoluto de paridade observada e explicitar quando a mitigação piora o resultado. [IBM, calibração](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/calibration-jobs)
- **Busca e três próximos:** GitHub: “Qiskit Mthree readout mitigation calibration drift”; arXiv: “temporal drift readout error mitigation quantum”. [Mthree](https://github.com/Qiskit/qiskit-addon-mthree) implementa mitigação; [Nation et al.](https://arxiv.org/abs/2108.12518) descrevem a abordagem escalável; [Drift-resilient mid-circuit measurement](https://arxiv.org/abs/2506.11270) trata deriva em medições intermediárias. Equivalente público para o protocolo longitudinal pequeno, com a planilha de custos e dados IBM, **UNVERIFIED**.
- **Notas:** **3 / 5 / 5**. A coleta no hardware depende de quota e repetição das janelas.

## 3. Benchmark de generalização geográfica com MapBiomas

- **Descrição:** Construir classificação binária simples de classes de cobertura do Cerrado a partir de amostras pequenas.
- Rotular pelo MapBiomas e extrair atributos espectrais Sentinel-2 sem incluir a classe no vetor de entrada.
- Comparar kernel quântico e modelos clássicos com blocos geográficos e ano de teste definidos previamente.
- **Execução e MVP (~4 semanas):** 4 qubits com feature map e circuito de sobreposição, Aer ideal e com shot noise. Cerca de 100–150 amostras, apenas duas classes, normalização treinada na partição de treino. Baselines linear e SVM RBF com orçamento comparável de ajuste; medir F1 macro, custo da matriz de kernel e incerteza por bloco. Publicar manifesto e script de obtenção se a redistribuição dos recortes ficar **UNVERIFIED**. [MapBiomas, downloads](https://brasil.mapbiomas.org/downloads/baixe-mapas-recortados-geotiff-via-google-earth-engine/) · [Qiskit ML](https://github.com/qiskit-community/qiskit-machine-learning)
- **Busca e três próximos:** GitHub: “MapBiomas quantum kernel Cerrado” e “quantum kernel remote sensing”; arXiv: “satellite image classification neural quantum kernels”. [QNN4EO](https://github.com/ESA-PhiLab/QNN4EO) cobre QML em observação da Terra; [Satellite Image Classification with Neural Quantum Kernels](https://arxiv.org/abs/2409.20356) cobre kernel em satélite; [MapBiomas Cerrado](https://github.com/mapbiomas-brazil/cerrado) fornece contexto de dados e processamento. Equivalente público com esse recorte e validação espacial **UNVERIFIED**.
- **Notas:** **4 / 4 / 5**. O maior custo esperado é preparar dados e evitar vazamento espacial.

## 4. Laboratório CHSH em português com incerteza de shots

- **Descrição:** Construir um laboratório que leve o leitor de um par de Bell ao cálculo de CHSH.
- Permitir que o aluno varie shots e ruído e observe quanto a incerteza muda em repetições.
- Incluir controles com estado separável, interpretação da saída e exercícios autocorrigíveis em português.
- **Execução e MVP (~4 semanas):** Circuitos de dois qubits para quatro escolhas de bases em Aer e demonstração IBM opcional. Notebook executável, três exercícios e intervalos para o cenário de amostragem definido. Enquadrar como experimento em processador e exercício estatístico, sem alegação experimental de Bell sem loopholes. [Tutorial IBM](https://qiskit.qotlabs.org/docs/tutorials/chsh-inequality)
- **Busca e três próximos:** GitHub: “CHSH Qiskit português” e “CHSH Bell Qiskit”; arXiv: “CHSH finite data guarantees”. [chsh-bell-test-qiskit](https://github.com/scottdhughes/chsh-bell-test-qiskit) é demonstração executável; [doQumentation PT](https://pt.doqumentation.org/) já oferece material em português; [Fisher-Information Certification from Bell Statistics](https://arxiv.org/abs/2610.16702) cobre estatística finita. Equivalente com exercícios autocorrigíveis e análise de repetição em português **UNVERIFIED**.
- **Notas:** **2 / 5 / 4**. Bom projeto didático, com inovação concentrada na avaliação do aluno.

## 5. Estabilidade de layouts calibrados para circuitos congelados

- **Descrição:** Selecionar layouts por calibração antiga e medir quanto sua qualidade muda em coletas futuras.
- Fixar circuito lógico, profundidade e semente de transpiler para isolar o efeito da escolha física.
- Comparar políticas de atualização de layout e publicar rankings pareados por timestamp.
- **Execução e MVP (~4 semanas):** 3–6 qubits para GHZ, circuitos espelho e paridade; Aer com snapshots disponíveis ou drift sintético e rodada IBM opcional. Comparar layout fixo, heurístico atualizado e escolha aleatória emparelhada por conectividade. Medir sucesso e correlação entre ranking previsto e observado. [Mapomatic](https://github.com/qiskit-community/mapomatic)
- **Busca e três próximos:** GitHub: “mapomatic calibration drift benchmark”; arXiv: “qubit mapping temporal calibration drift”. [Mapomatic](https://github.com/qiskit-community/mapomatic) já seleciona layouts; [Fast-feedback protocols](https://arxiv.org/abs/2512.07815) estuda deriva/calibração; [When does calibration-aware compilation transfer to quantum hardware?](https://iopscience.iop.org/article/10.1088/2058-9565/aeb8eb) já examina ranking, deriva e atualização. Sobreposição direta; novidade do corpus de circuitos espelho com snapshots **UNVERIFIED**.
- **Notas:** **2 / 4 / 4**. A qualidade do replay depende dos dados disponíveis; reportar drift sintético separadamente.

## 6. Grafos de transporte paulistano como benchmark de caminhadas

- **Descrição:** Usar subgrafos reais de linhas ou conexões de transporte público para comparar espalhamento a partir de estações.
- Definir previamente um experimento de robustez topológica sob retirada de conexões e publicar os recortes.
- Comparar caminhada contínua quântica com difusão clássica e medidas de conectividade sob as mesmas perturbações.
- **Execução e MVP (~4 semanas):** Recortes de 8 ou 16 vértices a partir de GTFS ou fonte auditável; codificar vértices em 3–4 qubits e sintetizar a evolução de um Hamiltoniano de adjacência. Conferir o circuito com exponenciação matricial clássica. Reportar probabilidade em regiões alcançáveis, custo de síntese e sensibilidade ao tempo, sem usar a dinâmica como previsão de fluxo de passageiros. Direitos do feed escolhido para redistribuição **UNVERIFIED**. [SPTrans](https://www.sptrans.com.br/desenvolvedores)
- **Busca e três próximos:** GitHub: “quantum public transit São Paulo GTFS quantum walk” e “Qiskit graph walks”; arXiv: “continuous-time quantum walks transport efficiency”. [qiskit-graph-walks](https://qiskit.github.io/ecosystem/pypi/qiskit-graph-walks/) expõe ferramentas de caminhada; [Transport Efficiency](https://arxiv.org/abs/2011.13794) estuda transporte em grafos; [public-transit-graph-theory](https://github.com/cintia-shinoda/public-transit-graph-theory) analisa a robustez do transporte paulistano. Benchmark público com esses dados, perturbações pareadas e circuitos **UNVERIFIED**.
- **Notas:** **4 / 4 / 4**. Os recortes pequenos permitem verificação exata e limitam inferência sobre a rede completa.

## 7. Benchmark de alocação de shots com custo total auditável

- **Descrição:** Medir quanto a estimativa de uma soma de Paulis melhora ao repartir shots segundo o ruído observado.
- Fixar os grupos de medição e comparar orçamento uniforme e duas políticas que usam um piloto.
- Disponibilizar manifesto de circuitos e contabilização do piloto, execução e erro estatístico.
- **Execução e MVP (~4 semanas):** 4–6 qubits, três observáveis e duas famílias de estado em Aer. Usar referência por statevector; registrar RMSE em várias sementes e apresentar o desempenho sob orçamento idêntico, incluindo falhas do piloto com pouca amostra. Rodada IBM opcional. [Aer](https://github.com/Qiskit/qiskit-aer)
- **Busca e três próximos:** GitHub: “Qiskit shot planner allocation benchmark”; arXiv: “Pauli measurement shot-efficient design”. [qiskit-shot-planner](https://github.com/marcjermaine-pontiveros/qiskit-shot-planner) é um planejador existente; [Fast and shot-efficient Pauli-basis measurement design](https://arxiv.org/abs/2612.11980) trabalha desenho de medições; [QC-App-Oriented-Benchmarks](https://github.com/SRI-International/QC-App-Oriented-Benchmarks) é referência de infraestrutura de benchmarks. Equivalência do protocolo de custos e casos fixos **UNVERIFIED**; risco de duplicar o planejador.
- **Notas:** **2 / 5 / 4**. Delimitar a contribuição a um estudo reproduzível com custo total.

## 8. Sensores de qualidade da água com benchmark de detecção tardia

- **Descrição:** Selecionar poucos sensores para detectar contaminação em cenários simulados numa rede de distribuição.
- Dar peso extra à detecção tardia e avaliar separadamente cenários usados para escolher sensores e cenários retidos.
- Comparar circuitos de QAOA com solução exata e heurística gulosa em uma pequena sub-rede.
- **Execução e MVP (~4 semanas):** Derivar instâncias de 6–10 posições candidatas do Net3/WNTR, com janela discreta de atraso e número fixo de sensores. QAOA em Aer, com custo quadrático explicitando qualquer aproximação e avaliação final na mesma função hidráulica para todos os métodos. Medir qualidade, inviabilidade, custo de otimização/compilação e tempo de simulação. [WNTR Net3](https://github.com/USEPA/WNTR/blob/main/examples/networks/Net3.inp)
- **Busca e três próximos:** GitHub: “water distribution sensor placement quantum QAOA”; arXiv: “sensor placement water distribution quantum”. [WDN_Sensor_Placement](https://github.com/SECQUOIA/WDN_Sensor_Placement) já compara solvers clássicos e quânticos; [Solving Sensor Placement Problems in Real Water Distribution Networks](https://arxiv.org/abs/2108.04075) usa computação adiabática; [Feasibility-Aware Hybrid Quantum Optimization](https://arxiv.org/abs/2612.00353) estuda problemas de cobertura. A aplicação já tem equivalente público amplo. A novidade do protocolo temporal fora da amostra segue **UNVERIFIED**.
- **Notas:** **1 / 4 / 4**. Precedente direto reduz a adequação ao critério de originalidade.

## Top 3

1. **Contratos para circuitos dinâmicos.** Melhor equilíbrio entre implementação quântica e engenharia de software. A entrega verificável é um corpus pequeno de contratos por ramo que diagnostique mutações sem falsos alarmes acima do critério estatístico adotado. Riscos: cobertura dependente dos casos e sobreposição com equivalência semântica. Limitar o MVP a operações e ramos explícitos. [QCEC](https://github.com/munich-quantum-toolkit/qcec) · [Equivalência dinâmica](https://arxiv.org/abs/2106.01658)
2. **MapBiomas com validação espacial.** Combina dataset brasileiro, circuitos de sobreposição e comparação clássica clara. Pode render um resultado de currículo mesmo se o kernel RBF ganhar. Riscos: vazamento espacial, custo quadrático de estimar o kernel e direitos de redistribuição. A entrega mínima é um split congelado, baseline forte e matriz reproduzível. [MapBiomas](https://brasil.mapbiomas.org/downloads/baixe-mapas-recortados-geotiff-via-google-earth-engine/) · [Kernel para imagens de satélite](https://arxiv.org/abs/2409.20356)
3. **Idade da calibração e mitigação de leitura.** Tem a demonstração mais direta em hardware real e uma pergunta mensurável. Riscos: quota, fila, mudança de backend e confusão entre deriva de leitura e de portas. Usar estados-base para diagnóstico e blocos pareados, registrando data, backend e qubits físicos; o simulador valida o método de análise separadamente. [Mthree](https://github.com/Qiskit/qiskit-addon-mthree) · [IBM Open Plan](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview)

Nenhum dos oito desenhos pressupõe vantagem quântica. Para os comparativos, os tamanhos pequenos servem à auditoria clássica e reportam qualidade, custo de preparação, compilação, shots e incerteza. Para o trabalho em hardware, declarar fila e quota à parte, bem como resultados negativos. A conclusão se restringe às instâncias, dados e dispositivos observados. [Benchmarking de aplicações quânticas](https://github.com/SRI-International/QC-App-Oriented-Benchmarks)
