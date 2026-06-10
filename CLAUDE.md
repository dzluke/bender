# CLAUDE.md

Standing guidance for any Claude Code session working in this repository. Read this before making changes.

## What this project is

A research framework for **network bending** of diffusion models: applying transformations (rotation, scalar addition, thresholding, noise injection, etc.) to a model's internal tensors *during* generation — e.g. "at denoising step 10, rotate the latent by 30°, then continue diffusing." The framework is for running experiments that show how different transforms, transform parameters, and the step at which a bend is applied affect generated output.

First and reference model: Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`).

## The most important distinction: representation vs activation bending

These are two **separate** concepts. Keep them separate in code, naming, config keys, and output folders. Never blur them.

- **Representation bending** — transforms the **latent `x_t`** *between* denoising steps, via the diffusers pipeline's `callback_on_step_end`. Model-agnostic. This is the primary, fully-supported path.
- **Activation bending** — transforms intermediate tensors *inside* the UNet during a forward pass, via `register_forward_hook` on submodules. This is the original network-bending technique (Broad, Leymarie & Grierson) and is the more advanced path.

Every `Bend` declares its `kind` (`representation` or `activation`). If a kind isn't implemented yet, it should raise a clear "not yet implemented" error rather than silently doing nothing.

## Core architecture — do not bypass it

Bending is implemented **outside** the model. Do **not** reimplement samplers or fork model code as the default approach. Use HuggingFace Diffusers' non-invasive hooks (step-end callback for representations, forward hooks for activations). Patching model source is an explicit last-resort escape hatch for exotic interventions only — if you reach for it, say so and explain why nothing else works.

Three core abstractions, all extension surfaces — keep their interfaces stable and their docstrings current:

- **`Transform`** — parameterized `tensor -> tensor` callable, registered by string name.
- **`Bend`** — binds a `Transform` to a target: a `kind` (representation/activation), a schedule (which steps it fires on), and for activation bends a UNet module path.
- **`ModelAdapter`** — the per-model translation layer. Absorbs differences in loading, dtype/device, latent shape, and module structure so the runner/transforms/configs never special-case a model. A new model = a new adapter conforming to this interface, nothing else changed.

Registries (name → class) back transforms and models. Extension happens by registration, never by editing a central list.

## Conventions

### Transforms
- **Do NOT create one file per transform.** Transforms are tiny and there may be dozens. Group related ones into **category modules** (e.g. `geometric.py`, `arithmetic.py`, `stochastic.py`, `thresholding.py`).
- Adding a transform = add one small `@register_transform("name")` class to the appropriate category module. Adding a genuinely new category = a new module file.
- Parameters are named keyword arguments. Configs/API refer to transforms by registered string name.

### Python / tooling
- Managed with **uv**. Use `uv` for the venv, Python version pinning, and dependencies.
- Dependencies and metadata live in **`pyproject.toml`** with a `uv.lock`. **Never** create or use `requirements.txt`.
- Add dependencies with `uv add`, run code with `uv run`, sync with `uv sync`.
- Target hardware is a **local NVIDIA GPU (CUDA)**; default to fp16 and ensure the installed torch build matches CUDA. Don't assume CPU.

### Diffusers version sensitivity
- The diffusers callback API has changed across versions. Always verify `callback_on_step_end` against the **installed** version; older diffusers used a different `callback`/`callback_steps` signature. Do not write against the API from memory — check it.

### Experiments & output
- Bends are specifiable two ways, both supported: **YAML configs** for batch sweeps, and a **Python API** for ad-hoc runs.
- Every generation writes a **JSON metadata sidecar** (adapter, model id, dtype, scheduler, prompt, negative prompt, seed, generation params, full bend spec, fired step(s), timestamp) and the run snapshots its resolved config. Reproducibility is non-negotiable — always record the seed.
- Comparison **grids** are a primary deliverable (e.g. parameter value on one axis, application-step on the other).
- Results browsing is a lightweight local viewer/index. No heavyweight experiment trackers (no W&B).

## Working style in this repo

- Prefer correctness and clean abstractions over feature count.
- The three core abstractions are the agent-facing extension surface — keep their docstrings accurate when you change them, and update this file and the README if a convention changes.
- When adding a capability, follow the existing extension pattern (register, don't edit central code). If you find yourself editing the runner or config parser to add a transform or model, stop — the abstraction is being bypassed.
- A bend that produces output identical to the baseline is almost always a silent failure (e.g. transforming a copy that gets discarded, or a callback that doesn't return the modified latent). When in doubt, verify against a no-bend baseline with the same seed.