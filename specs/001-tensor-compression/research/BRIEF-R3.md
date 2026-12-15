# Brief R3 — Fase 0: compressão de LLMs em português com redes tensoriais (pesquisa, sem código)

Você é pesquisador. NÃO escreva código de produção, NÃO faça commit nem push. Grave cada relatório em
UTF-8 via Python (`open(path, 'w', encoding='utf-8')`; nunca `Set-Content`/`Out-File`). Português do
Brasil. Toda afirmação com link de fonte primária (GitHub, arXiv, Hugging Face, doc oficial). O que não
confirmar: `UNVERIFIED` — nunca chute. Pasta de saída (absoluta):
`C:\Users\User\Documents\GitHub\tensor-llm-ptbr\specs\001-tensor-compression\research\`

## Contexto

Projeto open source de portfólio: biblioteca Python que comprime modelos de linguagem abertos em
português usando redes tensoriais de inspiração quântica (MPO / tensor train, como no CompactifAI —
arXiv 2401.14109, código fechado da Multiverse Computing), medindo tamanho, velocidade e qualidade
antes/depois, com comparação honesta contra quantização, SVD de baixo posto e poda. Entregas públicas
previstas: pacote `pip`, modelos comprimidos no Hugging Face, relatório reproduzível.

## Perguntas — um arquivo por tema

1. `R3a-novidade.md` — Existe reprodução aberta do CompactifAI? Liste os projetos abertos que comprimem
   LLMs decoder-only com MPO/tensor train/Tucker (GitHub, Hugging Face, arXiv com código): estrelas,
   última atualização, modelos testados, se publicam métricas. Existe algo para modelos em português?
   Existe modelo comprimido por rede tensorial publicado no Hugging Face? Conclua o que seria novo.
   Ponto de partida já visto: `krzysztofwos/torch-mpo`, `Richard-Valenz/Compressible-Tensor-Language-Models`,
   `murdok1982/TensorCompact-Engine`, arXiv 2605.19842.
2. `R3b-modelos-e-avaliacao.md` — Modelos abertos em português (ex.: família Tucano, TeenyTinyLlama,
   Gervásio, GlórIA, outros) e multilíngues pequenos fortes em português: tamanhos, arquitetura, licença.
   Benchmarks e corpora em português para avaliar (perplexidade, ENEM, BLUEX, OAB, ASSIN2, FaQuAD,
   tarefas do Open PT LLM Leaderboard): licença, se rodam no `lm-evaluation-harness` ou equivalente, custo.
   Recomende 2–3 modelos-alvo e um conjunto mínimo de avaliação.
3. `R3c-metodo-e-baselines.md` — Método do CompactifAI em detalhe (quais camadas, dimensão de ligação,
   decomposição por SVD sequencial, "healing"/re-treino curto e por quanto tempo, resultados alegados).
   Variações publicadas desde então. Baselines obrigatórios e ferramentas que rodam no Windows com CUDA:
   quantização int8/int4 (bitsandbytes, GPTQ, AWQ, HQQ, GGUF), SVD de baixo posto (ASVD, SVD-LLM), poda
   (Wanda, SparseGPT). Dá para combinar rede tensorial + quantização?
4. `R3d-viabilidade.md` — Máquina: Windows 11, RTX 4060 Laptop 8 GB VRAM, 15 GB de RAM total (às vezes
   < 1 GB livre), Python 3.14 instalado. PyTorch/CUDA suportam Python 3.14 hoje? Se não, qual versão usar.
   Maior modelo que dá para decompor, avaliar e re-treinar (LoRA/healing) localmente; limites atuais de
   Colab e Kaggle gratuitos (GPU, horas, RAM). Bibliotecas de redes tensoriais (tensorly, quimb,
   tntorch, torch-mpo) e se são mantidas.

Ao terminar, crie `R3-RESUMO.md`: recomendação por tema em 1 linha, lista de `UNVERIFIED`, riscos que
mudam o escopo. Responda no terminal só: `R3 PRONTO` + caminhos.
