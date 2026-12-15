"""Save and load local, versioned MPO checkpoints."""

import json
from importlib.metadata import version
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from tnllm.mpo_linear import MPOLinear


FORMAT_VERSION = 1


def save_compressed(model, path, *, tokenizer, source, results_ref=None) -> None:
    """Save a compressed model and tokenizer to a new local directory.

    Source metadata supplies the model ID, revision, and license. Results may
    be linked later by supplying results_ref. The destination must be new.
    """
    if any(not isinstance(source.get(key), str) or not source[key]
           for key in ("id", "revision", "license")):
        raise ValueError("source must provide id, revision, and license")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)

    modules, cores, core_state_keys = {}, {}, set()
    for name, module in model.named_modules():
        if not isinstance(module, MPOLinear):
            continue
        modules[name] = {
            "in_features": module.in_features,
            "out_features": module.out_features,
            "in_factors": list(module.in_factors),
            "out_factors": list(module.out_factors),
            "padding": {
                "in": prod(module.in_factors) - module.in_features,
                "out": prod(module.out_factors) - module.out_features,
            },
            "bond_dims": [core.shape[-1] for core in module.cores[:-1]],
            "bias": module.bias is not None,
            "dtype": str(module.cores[0].dtype).removeprefix("torch."),
        }
        for index, core in enumerate(module.cores):
            cores[f"{name}.core.{index}"] = core.detach().cpu().contiguous()
            core_state_keys.add(f"{name}.cores.{index}")
    if not modules:
        raise ValueError("model contains no MPO layers")

    dense, aliases, seen = {}, {}, {}
    for name, tensor in model.state_dict().items():
        if name in core_state_keys:
            continue
        key = (tensor.device, tensor.dtype, tensor.data_ptr(), tensor.shape, tensor.stride())
        if tensor.numel() and key in seen:
            aliases[name] = seen[key]
        else:
            seen[key] = name
            dense[name] = tensor.cpu().contiguous()

    metadata = {
        "format_version": FORMAT_VERSION,
        "tnllm_version": version("tnllm"),
        "source": {key: source[key] for key in ("id", "revision", "license")},
        "modules": modules,
        "results_ref": results_ref,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".tnllm-") as temporary:
        staging = Path(temporary) / "checkpoint"
        staging.mkdir()
        model.config.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        if model.generation_config is not None:
            model.generation_config.save_pretrained(staging)
        save_file(dense, staging / "model.safetensors", metadata={
            "format": "pt",
            "tnllm_aliases": json.dumps(aliases, sort_keys=True),
        })
        save_file(cores, staging / "mpo_cores.safetensors")
        with (staging / "tnllm.json").open("w", encoding="utf-8", newline="\n") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        staging.rename(path)


def _load_dense(path: Path, device: str) -> tuple[dict, dict]:
    with safe_open(path, framework="pt", device=device) as file:
        dense = {name: file.get_tensor(name) for name in file.keys()}
        aliases = json.loads((file.metadata() or {}).get("tnllm_aliases", "{}"))
    for alias, original in aliases.items():
        if alias in dense or original not in dense:
            raise ValueError(f"invalid dense tensor alias: {alias!r}")
        dense[alias] = dense[original]
    return dense, aliases


def load_compressed(path, *, device="cpu") -> nn.Module:
    """Build the model from local config and load its dense tensors and MPO cores."""
    path = Path(path)
    with (path / "tnllm.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format version: {metadata['format_version']!r}")
    if not metadata["modules"]:
        raise ValueError("checkpoint contains no MPO layers")

    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    device = torch.device(device)
    with device:
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    dense, aliases = _load_dense(path / "model.safetensors", str(device))
    state = dict(dense)
    with safe_open(path / "mpo_cores.safetensors", framework="pt", device=str(device)) as file:
        remaining_keys = set(file.keys())
        for name, spec in metadata["modules"].items():
            original = model.get_submodule(name)
            in_features, out_features = spec["in_features"], spec["out_features"]
            if not isinstance(original, nn.Linear) or (
                original.in_features, original.out_features
            ) != (in_features, out_features):
                raise ValueError(f"invalid original dimensions for module {name!r}")
            in_factors, out_factors = spec["in_factors"], spec["out_factors"]
            bonds = [1, *spec["bond_dims"], 1]
            if spec["padding"] != {
                "in": prod(in_factors) - in_features,
                "out": prod(out_factors) - out_features,
            }:
                raise ValueError(f"invalid padding for module {name!r}")
            cores = []
            for index, shape in enumerate(zip(bonds[:-1], out_factors, in_factors, bonds[1:], strict=True)):
                key = f"{name}.core.{index}"
                if key not in remaining_keys:
                    raise ValueError(f"missing MPO tensor: {key}")
                core = file.get_tensor(key)
                if core.shape != shape or str(core.dtype).removeprefix("torch.") != spec["dtype"]:
                    raise ValueError(f"invalid shape or dtype for MPO tensor: {key}")
                cores.append(core)
                remaining_keys.remove(key)
            bias = dense.get(f"{name}.bias")
            if (bias is not None) != spec["bias"]:
                raise ValueError(f"invalid bias metadata for module {name!r}")
            mpo = MPOLinear(cores, in_features=in_features, out_features=out_features, bias=bias)
            model.set_submodule(name, mpo, strict=True)
            state.update({f"{name}.cores.{i}": core for i, core in enumerate(mpo.cores)})
        if remaining_keys:
            raise ValueError(f"unexpected MPO tensors: {sorted(remaining_keys)}")

    model.load_state_dict(state, strict=True, assign=True)
    for alias, original in aliases.items():
        prefix, _, leaf = alias.rpartition(".")
        original_prefix, _, original_leaf = original.rpartition(".")
        original_value = getattr(model.get_submodule(original_prefix), original_leaf)
        setattr(model.get_submodule(prefix), leaf, original_value)
    if (path / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model.checkpoint_metadata = metadata
    return model.eval()
