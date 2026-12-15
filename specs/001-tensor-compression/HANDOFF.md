# Handoff — 001 Compressão de LLMs em português com redes tensoriais

## Repositório

`C:\Users\User\Documents\GitHub\tensor-llm-ptbr` (git local, sem remoto ainda). Branch base:
`001-tensor-compression`. Cada tarefa em branch própria `t/<ID>` criada a partir da base atualizada.

## Leia antes de codar (nesta ordem)

1. `.specify/memory/constitution.md` — 7 princípios; I, II, III e VII são NON-NEGOTIABLE (medição honesta,
   licença, verificação executada, documentação ilustrada).
2. `specs/001-tensor-compression/spec.md` — histórias US1–US5, FR-001..015, SC-001..008.
3. `specs/001-tensor-compression/research.md` — decisões D1–D10 (modelos, avaliação, método, baselines,
   ambiente, recursos, documentação).
4. `specs/001-tensor-compression/plan.md` — stack, estrutura `src/tnllm/`, decisões técnicas fixadas
   (tolerâncias, contagem de bytes, velocidade).
5. `specs/001-tensor-compression/contracts/` — config YAML, JSON de resultado, formato do checkpoint, CLI.
6. `specs/001-tensor-compression/tasks.md` — sua tarefa, com `blockedBy`, `conflictKeys` e testes exigidos.
7. `specs/001-tensor-compression/analysis.md` — achados já corrigidos (não reintroduza A1).

## Tarefa

Biblioteca Python `tnllm` (Python 3.12 via `uv`, PyTorch CUDA cu128 no Windows) que comprime projeções
lineares de LLMs em português (Tucano) em MPO por TT-SVD, faz o forward por contração, salva/carrega o
checkpoint com núcleos, avalia contra int8/NF4/SVD plana e gera README e figuras a partir dos resultados.
Execute **somente a tarefa indicada na mensagem**.

## Regras inegociáveis

- Não toque em arquivos fora dos caminhos da sua tarefa; não edite `specs/` nem a constituição.
- Confirme API e versão na documentação oficial (PyTorch, transformers, bitsandbytes, safetensors,
  lm-evaluation-harness-pt) antes de usar; não invente flag nem função.
- Gate nasce vermelho: mostre o teste reprovando com entrada sabotada e depois passando.
- Nunca afrouxe, pule ou apague teste para ficar verde; nunca use `pytest.skip` para esconder falha.
- Arquivos de texto em UTF-8 (Python `open(..., encoding='utf-8')`); nunca `Set-Content`/`Out-File`.
- Nenhum script fecha processos. Se faltar RAM/VRAM, pare e reporte.
- Não baixe modelo grande fora de teste marcado `slow`.
- **Commit autônomo** na branch `t/<ID>`, Conventional Commits em inglês, autor = identidade git já
  configurada (sem `Co-Authored-By`). **Sem push, sem merge, sem publicar** em PyPI, Hugging Face ou GitHub.

## Verificação e relatório

Rode `uv run pytest` (unit + contract + integration sem `slow`) em árvore limpa após o commit e cole a
saída. No fim, responda com: branch e hash do commit; arquivos alterados; saída dos testes; o teste
sabotado reprovando; checklist dos critérios da tarefa (FR/SC); versões instaladas relevantes; lista de
`UNVERIFIED`.
