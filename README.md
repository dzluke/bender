# network-bending

A research framework for **network bending** of diffusion models: applying
transformations (rotation, scalar addition, thresholding, noise injection, …) to
a model's internal tensors *during* generation — e.g. *"at denoising step 10,
rotate the latent by 45°, then continue diffusing."*

First / reference model: **Stable Diffusion 1.5**.

---

## The core distinction: representation vs activation bending

These are two **separate** concepts and the codebase keeps them separate
everywhere (class names, config keys, output folders):

| | **Representation bending** | **Activation bending** |
|---|---|---|
| What it transforms | the **latent `x_t`** *between* denoising steps | intermediate tensors *inside* the UNet during a forward pass |
| How | diffusers `callback_on_step_end` | PyTorch `register_forward_hook` on UNet submodules |
| Model-agnostic? | yes | depends on module structure |
| Status | ✅ **implemented (Phase 1)** | ✅ **implemented (Phase 2)** |

Every `Bend` declares its `kind` (`representation` or `activation`). Both kinds
are implemented.

The framework is built **outside** the model using HuggingFace Diffusers'
non-invasive hooks — it does **not** reimplement samplers or fork model code.

---

## Setup (uv)

This project is managed with [uv](https://docs.astral.sh/uv/). Dependencies live
in `pyproject.toml` / `uv.lock` (no `requirements.txt`).

```bash
uv sync          # create the venv and install everything (incl. CUDA torch)
```

Torch is pulled from the PyTorch **CUDA** wheel index (configured in
`pyproject.toml`) because the target hardware is a local NVIDIA GPU. If your CUDA
build differs, edit the `pytorch-cu124` index URL and re-run `uv sync`.

Verify the GPU is visible:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Model checkpoint note

The default `model_id` is `runwayml/stable-diffusion-v1-5` (as specified). That
repo was removed from the HuggingFace Hub; if it can't be fetched the SD1.5
adapter automatically falls back to the community mirror
`stable-diffusion-v1-5/stable-diffusion-v1-5` and records the loaded id as
`model_id` in every metadata sidecar. Override explicitly with:

```bash
# env var
set BENDER_SD15_MODEL=stable-diffusion-v1-5/stable-diffusion-v1-5   # Windows
```

or `model_id:` in a YAML config / the `model_id=` API argument.

---

## Quick start

### Smoke test (verifies the whole pipeline)

```bash
uv run python scripts/smoke_test.py
```

Generates a baseline and a strongly-bent image with the same seed, confirms they
visibly differ, and that PNG + JSON sidecars were written. Outputs land in
`outputs/smoke_test/`.

### Python API (ad-hoc single runs)

```python
import bender as nb

# Rotate the latent 45° at denoising step 10:
bend = nb.make_bend("rotate", schedule=[10], angle=45)

result = nb.generate(
    prompt="a photograph of an astronaut riding a horse",
    seed=0,
    num_inference_steps=30,
    bends=[bend],
)
result.save("outputs/demo/astronaut_rot45")   # writes .png + .json sidecar
print(result.metadata["applied_steps"])        # -> [10]
```

`schedule` accepts: `"all"`, an int (`10`), a list (`[10, 11, 12]`), or a dict
(`{"type": "range", "start": 5, "end": 15}` / `{"type": "every_n", "n": 3}`).

### Activation bending (UNet forward hooks)

Transform tensors *inside* the UNet instead of the latent. Set
`kind="activation"` and name a UNet submodule:

```python
import bender as nb
from bender.api import get_loaded_adapter

adapter = get_loaded_adapter("sd15")
print(adapter.enumerate_modules()[:10])     # discover hookable module paths
# adapter.describe_modules() -> [(path, class_name), ...]

bend = nb.make_bend("multiply", kind="activation",
                    module_path="mid_block", schedule="all", factor=1.5)
nb.generate(prompt="...", seed=0, bends=[bend], adapter=adapter).save("outputs/act_demo")
```

Activation bends fire *during* the forward pass of each scheduled denoising step;
representation bends fire *after* it. Both share the same 0-based step index.
Verify with `uv run python scripts/activation_smoke_test.py`; sweep modules ×
parameters with `configs/example_activation_sweep.yaml`.

### Batch sweeps (YAML)

```bash
uv run python -m bender.runner configs/example_rotate_sweep.yaml
```

This expands a cartesian product of transform parameters × application-steps over
your prompts/seeds, writes every image + sidecar, snapshots the resolved config,
assembles comparison **grids** (e.g. angle across columns, step down rows), and
writes a static `index.html` results viewer. Open the printed `index.html` in a
browser.

---

## Built-in transforms

Grouped into **category modules** under `src/bender/transforms/`:

| Category module | Transforms |
|---|---|
| `geometric.py` | `rotate`, `flip` |
| `arithmetic.py` | `scalar_add`, `multiply`, `clamp` |
| `stochastic.py` | `gaussian_noise`, `dropout` |
| `thresholding.py` | `threshold`, `quantize` |

List them at runtime: `python -c "import bender as nb; print(nb.available_transforms())"`.

---

## Extension points

The three core abstractions are the agent-facing extension surface. Extend by
**registration**, never by editing central code.

### Add a transform
Add one small registered class to the appropriate category module — nothing else
changes:

```python
# in src/bender/transforms/arithmetic.py
from .base import Transform, register_transform

@register_transform("negate")
class Negate(Transform):
    def apply(self, tensor):
        return -tensor
```

A genuinely new *category* is a new module file imported in
`transforms/__init__.py`.

### Add a model
Write a thin adapter conforming to `ModelAdapter` (load / generate, plus the
reserved activation-hook methods) and register it:

```python
# src/bender/adapters/my_model.py
from .base import ModelAdapter, register_adapter

@register_adapter("my_model")
class MyModelAdapter(ModelAdapter):
    def load(self): ...
    def generate(self, prompt, *, seed, bends=(), **kw): ...
```

The runner, transforms, and configs stay unchanged. To find hookable UNet module
names for activation bending, call `adapter.enumerate_modules()` (or
`describe_modules()` for `(path, class)` pairs).

**Escape hatch:** patching model source code is reserved for exotic
interventions only — prefer the non-invasive callback/hook paths. If you must
patch, document why nothing else works.

---

## Output layout

```
outputs/<timestamp>_<experiment>/
  config.yaml              # copy of the input config
  resolved_config.json     # expanded axes, run count, versions
  images/
    000_<prompt>_seed0_<bendtag>.png
    000_<prompt>_seed0_<bendtag>.json   # full reproducible metadata sidecar
    ...
  grids/grid_*.png         # comparison grids
  index.html               # static results viewer
```

Each metadata sidecar records: model id (requested + loaded), prompt, seed, full
bend spec (transform + params + schedule), generation params, the steps the bend
actually fired on, library versions (torch / diffusers / transformers), and a
timestamp. **Reproducibility is non-negotiable — the seed is always recorded.**

---

## Project status / roadmap

- **Phase 1 (done):** representation bending, the four+ required transforms,
  SD1.5 adapter, Python API, YAML sweep runner, grids, metadata sidecars, static
  viewer, smoke test.
- **Phase 2:** activation bending — forward hooks on UNet submodules, module
  enumeration, `activation`-kind bends targeting module paths.
- **Phase 3:** richer experiment runner (multi-axis grids, many prompts), a
  cross-experiment results index.
- **Phase 4:** real-time UI for interactively tweaking parameters / step / seed.

See `CLAUDE.md` for standing guidance when working in this repo.
