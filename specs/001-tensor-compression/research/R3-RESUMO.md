# R3 — Resumo

- **Novidade.** Publicar artefato PT-BR com núcleos MPO persistidos, carregador e benchmark reproduzível. Já há pipelines MPO abertos. [R3a](R3a-novidade.md)
- **Modelos e avaliação.** Tucano 160M e 630M, Qwen3 0,6B Base opcional, com PPL em PT, FaQuAD-NLI e prova textual de termos conferidos. [R3b](R3b-modelos-e-avaliacao.md)
- **Método.** TT-SVD seletiva, com e sem healing, comparada com denso, int8/int4, SVD/ASVD e poda na mesma fronteira de custo e qualidade. [R3c](R3c-metodo-e-baselines.md)
- **Viabilidade.** Existe wheel CUDA para Python 3.14 no Windows x64. Validar 160M antes de 630M e reservar 3.12 como alternativa de compatibilidade. [R3d](R3d-viabilidade.md)

## UNVERIFIED

- Reprodução integral do CompactifAI, ranks e shapes por projeção, parâmetros e duração exata do healing.
- Checkpoints decoder-only com núcleos MPO/TT no Hub e projeto equivalente dedicado ao português; artefatos, estrelas e atualização dos casos indicados em R3a.
- Licenças dos espelhos e corpora indicados em R3b, direitos de republicação de derivados de Gervásio e GlórIA e desempenho comparável em português dos controles multilíngues.
- Integração dos backends Windows CUDA, artefatos GPTQ/AWQ/GGUF para o alvo, quantização direta de núcleos e aceleração real de poda.
- Maior modelo concluído localmente por fase, memória de pico, tempo e GPU/RAM/quotas efetivas da conta Colab ou Kaggle.

## Riscos que mudam o escopo

- **Qualidade e latência.** TT-LLM registra limites de recuperação. MPO pode economizar bytes e perder para SVD ou int4 em qualidade ou latência. Publicar a curva observada sem exigir vitória da técnica. [R3a](R3a-novidade.md) · [R3c](R3c-metodo-e-baselines.md)
- **Memória.** O snapshot local mostrou cerca de 371 MiB de RAM livre. Picos de decomposição e treino importam além do peso armazenado; usar piloto e adotar nuvem ou reduzir escopo quando o limite for atingido. [R3d](R3d-viabilidade.md)
- **Artefato e direitos.** Custos e permissões dependem das licenças e do carregador. Usar um modelo Apache-2.0 na primeira publicação e documentar bytes de quaisquer pesos-base exigidos para recarga. [R3a](R3a-novidade.md) · [R3b](R3b-modelos-e-avaliacao.md)
- **Transferência de desempenho.** Os números da Multiverse são de oito A10G; medir RTX 4060 separadamente antes de anunciar velocidade. [R3c](R3c-metodo-e-baselines.md)
