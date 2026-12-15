# Research — 001 Compressão de LLMs em português com redes tensoriais

Fontes detalhadas: `research/R3a`–`R3d` (Codex, 15/12/2026). Afirmações dos concorrentes conferidas por
Claude na API do GitHub e do Hugging Face no mesmo dia. Itens `UNVERIFIED` dos relatórios seguem
`UNVERIFIED` até medição própria.

## D1 — Posicionamento e novidade

- **Decision**: a contribuição é **empírica e de integração**: primeiro checkpoint aberto de modelo
  decoder em português com **núcleos MPO persistidos**, carregador funcional e **fronteira reproduzível
  qualidade × bytes × velocidade numa GPU de consumidor**, contra quantização, SVD e poda. Não se alega
  pioneirismo em MPO, healing ou compressão de decoders.
- **Rationale**: há implementações abertas de TT/MPO para LLMs, todas pequenas e sem checkpoint
  publicado: TT-LLM (8★, EMNLP 2026), TensorCompact-Engine (1★, sem teste em modelo real),
  Compressible-Tensor-Language-Models (4★, código "em breve"), tt-transformer (0★); CompactifAI tem só o
  repositório do produto (3★). Busca no Hugging Face por `mpo` e `tensor-train` não retornou checkpoint de
  LLM com núcleos tensoriais. Nada encontrado para português.
- **Alternatives**: "reprodução fiel do CompactifAI" — descartada como promessa, porque ranks, shapes e
  healing exatos do artigo são `UNVERIFIED` e exigem 8×A10G.
- **Risco aceito**: o TT-LLM relata perda difícil de recuperar acima de ~15% de bits poupados. O projeto
  publica a curva observada mesmo se MPO perder (constituição, Princípio I).

## D2 — Modelos-alvo

- **Decision**: `TucanoBR/Tucano-160m` para validar ponta a ponta; `TucanoBR/Tucano-630m` como modelo
  principal; `Qwen/Qwen3-0.6B-Base` como controle multilíngue opcional. Todos Apache-2.0 e decoder Llama
  ou compatível.
- **Rationale**: Apache-2.0 permite publicar derivados (Princípio II); 160M e 630M cabem na RTX 4060 de
  8 GB com folga para SVD e avaliação (pisos de pesos em 16 bits: 0,32 e 1,26 GB).
- **Alternatives**: Gervásio 7B (licença Llama 2 a conferir, não cabe na VRAM); GlórIA 1,3B (licença só
  para pesquisa); TeenyTinyLlama (sobreposição com Tucano, menor qualidade); Tucano 1,1B/2,4B como
  extensão futura, se a medição de memória permitir, ou no Kaggle.

## D3 — Avaliação

- **Decision**: conjunto mínimo: (a) perplexidade/NLL por janela deslizante em texto da Wikipedia PT
  (CC BY-SA), com split fixo e cada token contado uma vez, piloto de 10 mil tokens e rodada publicada com
  ≥ 50 mil; (b) FaQuAD-NLI (CC BY 4.0) pelo fork `eduagarcia/lm-evaluation-harness-pt` com commit fixado;
  (c) velocidade e memória: pico de VRAM e RAM, TTFT, prefill e decode com eventos CUDA, aquecimento e
  contexto/batch fixos. Opcionais: ENEM e BLUEX-v2, só depois de confirmar licença.
- **Rationale**: mínimo com licença clara, barato de rodar e próximo da avaliação oficial do Tucano.
- **Alternatives**: ASSIN2 e OAB (licenças `UNVERIFIED`), leaderboard PT completo (custo alto para 8 GB).

## D4 — Método de compressão

- **Decision**: TT-SVD (MPO) seletivo, com dimensão de ligação χ configurável por camada. Fatorar as
  dimensões de entrada e saída, intercalar índices, SVD truncada sequencial. Começar pelas projeções MLP
  dos blocos finais (menos sensíveis), estender por análise de sensibilidade. Embeddings, normalização e
  cabeça de saída ficam densos. No `forward`, **contração dos núcleos**, sem reconstruir a matriz densa;
  qualquer reconstrução usada em teste é contabilizada à parte. Variante combinada: MPO em FP16 + int4 nas
  camadas densas restantes, como no artigo.
- **Rationale**: é o método descrito no CompactifAI (Figura 1) e em Oseledets (TT); a contração é o que
  torna a economia real.
- **Alternatives**: Tucker em atenção + TT em FFN (TT-LLM) e quantizar os próprios núcleos — ablações
  futuras.

## D5 — Baselines

- **Decision**: obrigatórios: denso 16 bits; bitsandbytes LLM.int8 e NF4 4-bit; SVD plana por matriz com
  o mesmo orçamento de bytes. Desejáveis (entram se rodarem no Windows sem atrito): ASVD/SVD-LLM, Wanda,
  GPTQ (GPTQModel), GGUF Q8_0/Q4_K_M no llama.cpp (relatado como runtime separado).
- **Rationale**: int8/NF4 e SVD são o que um avaliador espera ver; os desejáveis dependem de builds
  Windows `UNVERIFIED`.
- **Alternatives**: AWQ (AutoAWQ arquivado), SparseGPT (sobreposição com Wanda).

## D6 — Re-treino curto (healing)

- **Decision**: treinar diretamente os núcleos MPO (e opcionalmente LoRA nas camadas densas), batch 1,
  128–512 tokens, gradient checkpointing e acumulação; orçamento fixo em tokens e tempo; corpus de
  re-treino em português **disjunto** dos dados de avaliação (Wikipedia PT com split separado e
  verificação de sobreposição por hash). Rodadas acima de 630M ou longas vão para o Kaggle.
- **Rationale**: PEFT não conhece o módulo MPO customizado; treinar os núcleos é o caminho direto.
- **Alternatives**: destilação por fatias (2605.19842), possível evolução.

## D7 — Ambiente

- **Decision**: Python **3.12** em ambiente virtual gerenciado por `uv`, dependências fixadas; PyTorch
  CUDA (cu128) para Windows x64. TensorLy só como referência nos testes de decomposição; implementação
  própria em PyTorch.
- **Rationale**: existe wheel do PyTorch para 3.14, mas bitsandbytes, o harness e quantizadores são
  `UNVERIFIED` em 3.14; 3.12 reduz risco.
- **Alternatives**: 3.14 (reavaliar quando o resto da cadeia confirmar suporte).

## D8 — Recursos da máquina

- **Decision**: toda execução verifica antes RAM e VRAM livres contra uma estimativa e aborta com mensagem
  clara; carregamento e decomposição camada a camada; pico medido e registrado. Execuções pesadas nunca
  rodam ao mesmo tempo que outros agentes pesados; nenhum script fecha processos do usuário.
- **Rationale**: a máquina chegou a ~370 MB de RAM livre durante a pesquisa (Princípio V).

## D9 — Documentação e figuras

- **Decision**: README em português com resumo em inglês, nas seções da US5. Diagramas em Mermaid (renderiza
  no GitHub): conceito (matriz → cadeia de núcleos com χ) e fluxo. Gráfico tamanho × qualidade e tabela
  gerados por script (matplotlib → SVG em `docs/figures/`) a partir de `results/*.json`, com teste que
  altera um resultado de fixture e exige mudança na figura. `docs/`: conceitos (redes tensoriais e MPO para
  leigos), uso, metodologia, resultados.
- **Rationale**: Princípio VII.

## D10 — Publicação

- **Decision**: repositório público no GitHub quando o plano estiver aprovado; pacote `pip` e modelos no
  Hugging Face só no fim (US4), com autorização do mantenedor, token fora do repositório e trava de licença.
- **Rationale**: publicação externa é ação irreversível; exige ordem explícita.
