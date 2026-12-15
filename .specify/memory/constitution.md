<!--
Sync Impact Report
- Version change: template → 1.0.0 (first ratification)
- Principles defined: I. Honest Measurement; II. License Fidelity; III. Executed Verification;
  IV. Reproducibility; V. Resource Awareness; VI. Simplicity
- Added sections: Scope and Rights; Development Workflow; Governance
- Removed sections: none
- Templates:
  - ✅ .specify/templates/plan-template.md — "Constitution Check" reads gates from this file; no edit needed.
  - ✅ .specify/templates/spec-template.md — no mandatory section conflicts.
  - ⚠ .specify/templates/tasks-template.md — states tests are OPTIONAL. This conflicts with Principle III.
    The template is NOT edited (Spec Kit overwrites templates on upgrade); this constitution prevails
    by the Precedence rule: every user story in tasks.md MUST include test tasks.
- Deferred TODOs: project name is provisional (`tensor-llm-ptbr`).
-->

# tensor-llm-ptbr Constitution

## Core Principles

### I. Honest Measurement (NON-NEGOTIABLE)

Every published claim (compression ratio, memory, speed, quality) MUST come from a script in this
repository, with model revision, dataset revision, seeds, hardware and library versions recorded next to
the number. Tensor-network compression is always compared with the baselines chosen in research
(quantization, low-rank SVD, pruning) at a comparable size or memory budget, on the same evaluation.
Results where the tensor-network method loses are published with the same prominence as wins. The
project never claims quantum advantage: "quantum-inspired" names the mathematics (tensor networks from
many-body physics), not a quantum speed-up.

### II. License Fidelity (NON-NEGOTIABLE)

A compressed model is a derived work: it is published only if the source model's license allows
redistribution of derivatives, and it carries that license and attribution. Datasets are used and cited
under their licenses; evaluation sets are never redistributed when their license forbids it. Model cards
state the source model, method, measured quality loss and known limits.

### III. Executed Verification (NON-NEGOTIABLE)

Nothing is "done" without verification that was actually executed and whose output is shown: tests, an
evaluation run, or a build. Every user story ships with tests. Numerical code is tested against small
cases with known exact results (for example, decomposing and reconstructing a matrix at full bond
dimension must reproduce it within tolerance). A new gate is accepted only after it is shown to fail on a
deliberately corrupted input. A green result on a dirty working tree does not count. Whatever could not
be verified is reported as UNVERIFIED.

### IV. Reproducibility

Dependencies are pinned. Every experiment is a versioned config file; its results are stored as
versioned JSON next to the config. Anyone with comparable hardware can rerun a published table with one
documented command. Randomness is seeded.

### V. Resource Awareness

The default target is a laptop GPU with 8 GB of VRAM and limited system RAM. Experiments state their peak
VRAM and RAM. Work that does not fit runs on a documented free cloud notebook, not on hidden resources.
Scripts fail fast with a clear message when memory is insufficient; they never kill other processes.

### VI. Simplicity

Python and PyTorch are the default stack. Any additional dependency (tensor-network library, quantization
toolkit, evaluation harness) MUST be justified in the feature research. No service, database or web
front end until a feature needs one.

## Scope and Rights

- In scope: open-weight decoder-only language models that are strong in Brazilian Portuguese; tensor
  network decompositions (MPO / tensor train and close variants) of their weights; short recovery
  training ("healing"); evaluation in Portuguese.
- Out of scope: training models from scratch; closed models; claims about quantum hardware.
- Code: MIT. Compressed models: the source model's license. Reports: CC BY 4.0.

## Development Workflow

- Spec Kit drives every feature: spec, plan and tasks in `specs/NNN-*/` before code.
- Code, identifiers, comments and commit messages in English; specs and documentation in Brazilian
  Portuguese; model cards and README in Portuguese with an English summary.
- Conventional Commits; work happens on feature branches; `main` receives only reviewed merges.
- Irreversible operations (force push, history rewrite of a published branch, deleting a published model)
  require explicit maintainer approval.
- Secrets (Hugging Face tokens, API keys) never enter the repository. Text files are written in UTF-8.

## Governance

Precedence: explicit maintainer instruction > this constitution > feature artifacts (spec, plan, tasks)
> tool templates and defaults. Where a Spec Kit template conflicts with this constitution, the
constitution prevails and the conflict is recorded in the Sync Impact Report instead of editing the
template.

Amendments are made by editing this file with a Sync Impact Report and a version bump (MAJOR: principle
removed or redefined; MINOR: principle or section added or materially expanded; PATCH: wording). Every
plan runs the Constitution Check; a NON-NEGOTIABLE principle that fails blocks delivery. A feature cannot
amend the constitution as part of its own deliverable.

**Version**: 1.0.0 | **Ratified**: 2026-12-15 | **Last Amended**: 2026-12-15
