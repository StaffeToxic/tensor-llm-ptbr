# Brief R4 — Segundo projeto: computação quântica de verdade, "meio inédito" (pesquisa, sem código)

Você é pesquisador. NÃO escreva código, NÃO faça commit nem push. UTF-8 via Python. Português do Brasil.
Toda afirmação de "existe / não existe" com link (GitHub, arXiv, PyPI, Hugging Face). O que não confirmar:
`UNVERIFIED`. Faça este brief só depois de terminar o R3. Grave em:
`C:\Users\User\Documents\GitHub\tensor-llm-ptbr\specs\001-tensor-compression\research\R4-quantico.md`

## Objetivo

O mantenedor quer, além do projeto de compressão de LLM, um projeto de **computação quântica** (circuitos
executados em simulador e, se possível, em hardware IBM gratuito) que seja o mais inédito possível e valha
para o currículo. Restrições: nada de QPSO/WEC/otimização de layout (ele já tem); nada que pressuponha
vantagem quântica; máquina com RTX 4060 8 GB e pouca RAM livre.

## Candidatos a verificar a fundo

1. **Processamento de linguagem natural quântico (QNLP) em português.** Modelos composicionais
   (DisCoCat/DisCoCirc, biblioteca `lambeq` da Quantinuum) treinados em tarefas de português (ex.:
   classificação de sentenças, ASSIN2). Existe gramática/parser para português no lambeq ou em outro lugar?
   Existe QNLP publicado em português (artigo ou código)? Combina com o projeto de LLM em PT-BR.
2. **Kernel quântico para cobertura do solo do Cerrado (MapBiomas)** com validação espacial por blocos e
   baseline clássico forte (já levantado no R2; confirmar a fundo a ausência de equivalente).
3. **Reservoir computing quântico para séries do setor elétrico brasileiro** (carga ou vazão do ONS, dados
   abertos), contra echo state network e modelos clássicos com o mesmo orçamento.
4. **Quantum circuit Born machine (QCBM) para gerar séries sintéticas da B3**, contra GAN/cópula clássicos;
   verificar precedentes em finanças.

Pode acrescentar até 2 candidatos seus se forem mais inéditos que estes.

Requisito do mantenedor: o projeto escolhido terá página principal que introduz e explica o tema para
leigos, com figuras (diagramas de circuito, conceito e gráficos de resultado). Para cada candidato, diga
quais 3 figuras melhor explicariam o projeto e se é possível gerá-las por script.

## Para cada candidato

Descrição em 3 linhas; os 3 trabalhos públicos mais próximos (com link); o que seria novo; MVP de ~4 semanas;
viabilidade (simulador local, IBM Open Plan); dados e licença; notas 1–5 em novidade, viabilidade e valor
de currículo. Termine com um ranking e a recomendação de 1 projeto, com riscos.

Responda no terminal só: `R4 PRONTO` + caminho.
