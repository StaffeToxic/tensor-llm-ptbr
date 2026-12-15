# Quickstart — validação ponta a ponta (alvo: < 30 min na RTX 4060)

```powershell
uv venv --python 3.12
uv sync
uv run tnllm resources                      # confere RAM/VRAM livres antes de tudo
uv run pytest tests/unit tests/contract     # rápidos, sem download
uv run pytest tests/integration -m "not slow"   # modelo Llama minúsculo aleatório
uv run tnllm run configs/tucano160m-pilot.yaml  # piloto: denso, mpo χ∈{16,32,64}, int8, nf4, svd_flat
uv run tnllm report
```

Resultado esperado:
- `results/tucano160m-pilot/*.json` com todas as variantes e `missing` vazio ou justificado.
- `docs/figures/tamanho-vs-qualidade.svg` com todas as variantes.
- README com o bloco de resultados atualizado.
- Um teste sabotado de cada gate reprovando (registrado no relatório de verificação da tarefa).
