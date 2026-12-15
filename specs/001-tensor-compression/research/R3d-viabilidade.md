# R3d — Viabilidade local e na nuvem

## Windows e Python

Em 15/12/2026, a consulta local somente leitura encontrou Python 3.14.3, RTX 4060 Laptop, 8.188 MiB de VRAM total, 7.954 MiB livres e driver 591.86. O Windows informou 16.052.596 KiB de RAM visível (~15,31 GiB) e 380.120 KiB livres (~371 MiB). São leituras instantâneas sem carga de modelo. [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/)

PyTorch distribui CUDA para Python 3.14 em Windows x86-64: o seletor inclui 3.14 e o índice cu128 contém, por exemplo, torch 2.11.0 com ABI cp314 e win_amd64. Uso de CUDA pelo PyTorch instalado e compatibilidade da cadeia inteira neste laptop **UNVERIFIED**. Usar ambiente Python 3.12 se harness, quantizador ou extensões não funcionarem com 3.14. Fixar wheel e verificar driver para a variante CUDA escolhida. [PyTorch Windows](https://pytorch.org/get-started/locally/) · [Wheels cu128](https://download.pytorch.org/whl/cu128/torch/) · [Compatibilidade CUDA](https://docs.nvidia.com/deploy/cuda-compatibility/)

## Teto de planejamento, sem execução de modelos

| Porte | Piso para pesos em 16 bits | Decompor e avaliar | Healing |
|---|---|---|---|
| Tucano 160M | 0,32 GB | Primeiro teste local, matriz por matriz, contexto curto após recuperar RAM. | Núcleos selecionados ou LoRA, batch 1, 128–256 tokens no piloto. |
| Tucano 630M / Qwen3 0,6B | 1,26 / 1,19 GB | Alvo local principal. Batch 1, contexto 256–512 inicialmente, com pico de SVD da maior projeção medido. | LoRA ou núcleos selecionados com checkpointing e acumulação de gradiente. |
| Tucano 1,1B / Qwen3 1,7B | 2,20 / 3,44 GB | Limite experimental de decomposição sequencial e avaliação em contexto curto, condicionado às medições. | Planejar no máximo 1,1B inicialmente; 1,7B só com folga medida ou na nuvem. |
| Tucano 2,4B / Llama 2 7B | 4,89 / 13,48 GB | 2,4B como extensão com carregamento fracionado; 7B denso excede a VRAM só em pesos. Inferência quantizada é outro cenário. | Encaminhar para nuvem ou restringir porte. |

Pisos por parâmetros × 2 bytes, GB decimais. Ativações, KV cache, logits, otimizador, gradientes, casting para FP32 e workspace da SVD ficam fora desses valores. Maior checkpoint realmente concluído por operação, latências e picos **UNVERIFIED**. Com menos de 1 GB de RAM livre, planejar recuperação de folga antes da rodada inteira e evitar CPU-offload para RAM pressionada. Medir separadamente carga, maior projeção, inferência e um passo de treino. Usar carregamento fracionado e liberar temporários entre camadas. [Tucano](https://huggingface.co/TucanoBR) · [Qwen](https://huggingface.co/Qwen/Qwen3-1.7B-Base) · [Llama 2](https://huggingface.co/meta-llama/Llama-2-7b-hf) · [Accelerate](https://huggingface.co/docs/accelerate/en/concept_guides/big_model_inference) · [SVD](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html)

LoRA padrão depende de módulos PEFT suportados; treinar núcleos diretamente é opção para MPO customizado. QLoRA é baseline de adaptação de pesos densos quantizados. Para destilação, avaliar fatias ou cache de ativações do professor, contabilizando disco e evitando carregar professor e aluno completos de uma vez. [Módulos PEFT](https://huggingface.co/docs/peft/en/developer_guides/custom_models) · [QLoRA](https://arxiv.org/abs/2305.14314) · [Slice-wise Distillation](https://arxiv.org/abs/2605.19842)

## Nuvem gratuita

| Serviço | GPU, horas e memória |
|---|---|
| Colab | FAQ indica até 12 h por notebook gratuito, conforme disponibilidade e uso. Documentação exemplifica T4 sujeito a quota. GPU garantida, RAM fixa e quota semanal **UNVERIFIED**, pois limites são dinâmicos. [FAQ](https://research.google.com/colaboratory/faq.html) · [Recursos](https://colab.research.google.com/notebooks/pro.ipynb) |
| Kaggle | Docs indicam até 12 h por sessão CPU/GPU, 30 GB de RAM na configuração geral descrita e quota semanal GPU de 30 h ou mais dependendo da demanda. O guia cita P100. GPU disponibilizada à conta, RAM real da modalidade GPU e quota individual **UNVERIFIED**. Planejar checkpoint retomável entre sessões. [Notebooks](https://www.kaggle.com/docs/notebooks) · [Uso GPU](https://www.kaggle.com/docs/efficient-gpu-usage) |

## Bibliotecas e atividade

| Biblioteca | Estado em 15/12/2026 |
|---|---|
| TensorLy | 1.694 estrelas, último commit 14/12/2026. TT/TT-matrix/Tucker, backend PyTorch. Boa referência de fatoração. [GitHub](https://github.com/tensorly/tensorly) · [TT-matrix](https://tensorly.org/stable/modules/generated/tensorly.decomposition.tensor_train_matrix.html) |
| TensorLy-Torch | 84 estrelas, último commit 12/08/2026. Camadas fatorizadas e backend PyTorch; serve de comparação de contração. [GitHub](https://github.com/tensorly/torch) |
| quimb | 682 estrelas, último commit 08/12/2026. Redes tensoriais gerais e contração. Desempenho e integração exata em Windows CUDA **UNVERIFIED**. [GitHub](https://github.com/jcmgray/quimb) |
| tntorch | 313 estrelas, último commit 23/05/2024. TT/Tucker com PyTorch. Atividade observada menor, compatibilidade atual **UNVERIFIED**. [GitHub](https://github.com/rballester/tntorch) · [PyPI](https://pypi.org/project/tntorch/) |
| torch-mpo | PyPI 0.2.3 disponível; repositório indicado retornou 404 na API. Manutenção, estrelas e integração CUDA/Python 3.14 **UNVERIFIED**. [PyPI](https://pypi.org/project/torch-mpo/) · [GitHub indicado](https://github.com/krzysztofwos/torch-mpo) |

**Escolha.** TensorLy como referência de decomposição e PyTorch para a contração medida no laptop. Validar Tucano 160M ponta a ponta e então aumentar para 630M. [TensorLy](https://github.com/tensorly/tensorly) · [PyTorch SVD](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html)
