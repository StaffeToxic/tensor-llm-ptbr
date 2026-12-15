# Implementation Plan: Compressão de LLMs em português com redes tensoriais

**Branch**: `001-tensor-compression` | **Date**: 2026-12-15 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-tensor-compression/spec.md`; decisões em
[research.md](research.md).

## Summary

Biblioteca Python (`tnllm`) que substitui projeções lineares de modelos decoder em português por MPOs
(TT-SVD com dimensão de ligação χ), executa o `forward` por contração dos núcleos, salva/carrega o
checkpoint com núcleos persistidos, mede qualidade, bytes, memória e velocidade contra baselines
(denso, int8, NF4, SVD plana) e gera tabela, gráfico e README a partir de resultados versionados. Modelo
de validação Tucano-160m; principal Tucano-630m.

## Technical Context

**Language/Version**: Python 3.12 (ambiente `uv`), research D7.

**Primary Dependencies**: PyTorch (CUDA cu128, Windows x64), transformers, safetensors, bitsandbytes,
datasets, `lm-evaluation-harness-pt` (fork `eduagarcia`, commit fixado), matplotlib, PyYAML, psutil.
Testes: pytest; TensorLy só como dependência de teste (referência de TT). Versões exatas fixadas em
`pyproject.toml` + `uv.lock` na tarefa T001 após checar compatibilidade.

**Storage**: arquivos: checkpoints em `models/` (ignorado pelo git), resultados em `results/<experimento>/`
(JSON versionado), figuras em `docs/figures/` (SVG versionado).

**Testing**: pytest em três camadas: `tests/unit` (decomposição, contração, esquemas), `tests/integration`
(modelo Llama minúsculo aleatório criado no teste, sem download; e um teste marcado `slow` com
Tucano-160m), `tests/contract` (esquemas de config, resultado e checkpoint; README e figuras).

**Target Platform**: Windows 11, RTX 4060 Laptop 8 GB, 15 GB RAM; também Linux (Kaggle) para rodadas
pesadas.

**Project Type**: biblioteca Python + CLI.

**Performance Goals**: exemplo do README completo em < 30 min na máquina-alvo (SC-005); compressão do
Tucano-160m em minutos, sem estourar 8 GB de VRAM.

**Constraints**: RAM livre pode estar < 1 GB → pré-checagem de memória e processamento camada a camada
(D8); nada de CPU-offload para RAM pressionada; nenhum script fecha processos.

**Scale/Scope**: 2–3 modelos, ≥ 3 níveis de χ cada, 4 baselines obrigatórios.

## Constitution Check

| Princípio | Como o plano cumpre | Estado |
|---|---|---|
| I. Honest Measurement | baselines no mesmo orçamento (D5); todo número vem de `results/*.json` com ambiente; gráfico mostra todas as variantes | ✅ |
| II. License Fidelity | só modelos Apache-2.0 (D2); trava de licença na publicação (FR-008); avaliação com licença conferida (D3) | ✅ |
| III. Executed Verification | cada história com testes; teste de reconstrução com χ máximo e teste sabotado (fator corrompido deve reprovar); figuras com teste sabotado | ✅ |
| IV. Reproducibility | `uv.lock`, configs YAML versionadas, sementes, um comando por tabela | ✅ |
| V. Resource Awareness | `tnllm.resources` com pré-checagem e registro de pico; camada a camada | ✅ |
| VI. Simplicity | PyTorch próprio para MPO; sem serviço/banco; TensorLy só em teste | ✅ |
| VII. Documentation | README e `docs/` evoluem por história; Mermaid + SVG gerado; teste de README | ✅ |

Nenhuma violação; sem entradas em Complexity Tracking.

## Project Structure

### Documentation (this feature)

```text
specs/001-tensor-compression/
├── spec.md
├── research.md            # D1–D10
├── research/              # relatórios R3a–R3d, briefs
├── plan.md                # este arquivo
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── experiment-config.md
│   ├── results-schema.md
│   ├── checkpoint-format.md
│   └── cli.md
└── tasks.md
```

### Source Code (repository root)

```text
src/tnllm/
├── __init__.py
├── factorize.py        # escolha de fatores de dimensão (ex.: 2048 → 8×16×16)
├── ttsvd.py            # TT-SVD: matriz → núcleos, com χ; reconstrução (só para teste/medição)
├── mpo_linear.py       # nn.Module MPOLinear: forward por contração dos núcleos
├── compress.py         # aplica config a um modelo HF; seleção de camadas; relatório por camada
├── checkpoint.py       # salvar/carregar núcleos (safetensors) + metadata.json; carregador
├── resources.py        # pré-checagem e pico de RAM/VRAM
├── baselines/
│   ├── quant_bnb.py    # int8, NF4
│   └── svd_flat.py     # SVD por matriz com mesmo orçamento de bytes
├── evaluate/
│   ├── perplexity.py   # janela deslizante, tokens contados uma vez
│   ├── harness.py      # wrapper do lm-evaluation-harness-pt (FaQuAD-NLI)
│   └── speed.py        # TTFT, prefill, decode com cuda.Event
├── heal.py             # re-treino dos núcleos com orçamento fixo
├── report/
│   ├── figures.py      # results/*.json → docs/figures/*.svg
│   └── readme.py       # atualiza bloco de resultados do README entre marcadores
└── cli.py              # tnllm compress | evaluate | heal | report | run

configs/                # experimentos YAML (contracts/experiment-config.md)
results/                # JSON por variante (contracts/results-schema.md)
docs/
├── conceitos.md        # redes tensoriais e MPO para leigos
├── uso.md
├── metodologia.md
├── resultados.md
└── figures/            # *.svg gerados + fontes Mermaid embutidas nos .md
tests/
├── unit/  ├── integration/  └── contract/
README.md
pyproject.toml  uv.lock
```

**Structure Decision**: projeto único (biblioteca + CLI) em `src/tnllm`, porque não há serviço nem
interface web; separação por responsabilidade (decomposição, módulo, aplicação ao modelo, persistência,
avaliação, relatório) permite tarefas paralelas sem colisão de arquivos.

## Decisões técnicas fixadas

1. **Fatoração de dimensões**: cada dimensão d é fatorada em k fatores (k = 3 por padrão) próximos entre si;
   se d não fatora bem, preenche-se com zeros até o próximo valor fatorável, e o relatório registra o
   preenchimento. Regra exata e testes em T002.
2. **Tolerância (SC-001)**: com χ máximo, erro relativo de Frobenius ≤ 1e-5 em float32; o teste sabotado
   multiplica um núcleo por 1,01 e deve reprovar.
3. **Forward**: `MPOLinear` contrai a entrada com os núcleos em sequência (`torch.einsum`/`tensordot`),
   sem materializar a matriz densa; teste de equivalência com a camada densa original em χ máximo
   (tolerância 1e-4 em float32, 1e-2 relativo em bf16).
4. **Bytes**: "memória de pesos" = soma dos bytes de todos os tensores persistidos do checkpoint
   (núcleos + camadas densas restantes + metadados desprezíveis); SVD e poda usam a mesma conta.
5. **Mesmo orçamento**: para cada χ, calcula-se o número de bytes resultante; a SVD plana escolhe o posto
   que dá o mesmo total ±2%.
6. **Velocidade**: contexto 512, geração de 128 tokens, batch 1, 3 aquecimentos, 10 repetições,
   mediana e desvio; mesmo dtype por comparação.
7. **Resultados**: um JSON por (modelo, variante, avaliação), esquema versionado (`schema_version`).
8. **README**: bloco de resultados entre `<!-- results:start -->` e `<!-- results:end -->`, reescrito por
   `tnllm report`; o resto do README é manual.

## Riscos

| Risco | Mitigação |
|---|---|
| MPO perde para NF4/SVD na mesma memória | publicar a fronteira (Princípio I); o projeto vale pela medição honesta e pelo artefato |
| Forward por contração mais lento que denso | medir e publicar; documentar trade-off; ablação de ordem de contração |
| RAM livre < 1 GB | pré-checagem, camada a camada, Kaggle documentado |
| bitsandbytes/harness em Windows | Python 3.12; se falhar, rodar baseline no Kaggle e registrar ambiente |
| Agentes e experimentos disputando memória | experimentos com modelo real rodam com no máximo 1 agente ativo |

## Complexity Tracking

Nenhuma.
