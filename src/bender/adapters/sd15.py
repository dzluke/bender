"""Stable Diffusion 1.5 adapter.

Supports both kinds of bending:

* **Representation bending** — injected via the diffusers pipeline's
  ``callback_on_step_end``: after each denoising step the pipeline hands us the
  latent ``x_t``; we apply every representation bend whose schedule fires on that
  step and hand the modified latent back.
* **Activation bending** — PyTorch ``register_forward_hook`` on named UNet
  submodules: as a submodule's output passes through during a forward pass, we
  apply every activation bend targeting that module whose schedule fires on the
  current denoising step. A ``forward_pre_hook`` on the UNet maintains the
  0-based step counter — incremented once per UNet forward, i.e. once per
  denoising iteration — so activation and representation bends share the same
  step indexing. (Note: the default PNDM scheduler runs ``num_inference_steps + 1``
  iterations, so the last valid step index is ``num_inference_steps``.)

.. note::
   The original ``runwayml/stable-diffusion-v1-5`` repo was removed from the
   HuggingFace Hub. We keep it as the default ``model_id`` ("as given"), but if
   it cannot be fetched we fall back to the community mirror
   ``stable-diffusion-v1-5/stable-diffusion-v1-5``. Override with the
   ``BENDER_SD15_MODEL`` env var or the ``model_id`` constructor arg.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import os
from typing import Any, Dict, List, Sequence, Tuple

import torch

from ..bend import Bend, BendKind
from .base import GenerationResult, ModelAdapter, register_adapter

DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"
FALLBACK_MODEL_IDS = ["stable-diffusion-v1-5/stable-diffusion-v1-5"]


def _apply_to_output(output: Any, transform) -> Any:
    """Apply ``transform`` to a forward-hook output of varying shape.

    Handles the common UNet submodule return types: a bare ``Tensor``, a tuple
    whose first element is the primary tensor, or a diffusers ``ModelOutput``
    with a ``.sample`` tensor. Anything else is returned unchanged.
    """
    if isinstance(output, torch.Tensor):
        return transform(output)
    if isinstance(output, tuple):
        if output and isinstance(output[0], torch.Tensor):
            return (transform(output[0]),) + tuple(output[1:])
        return output
    sample = getattr(output, "sample", None)
    if isinstance(sample, torch.Tensor):
        output.sample = transform(sample)
        return output
    return output


@register_adapter("sd15")
class SD15Adapter(ModelAdapter):
    """Adapter for Stable Diffusion 1.5 (and compatible SD1.x checkpoints)."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.requested_model_id = (
            model_id or os.environ.get("BENDER_SD15_MODEL") or DEFAULT_MODEL_ID
        )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # fp16 on GPU (target hardware); fp32 on CPU where half is slow/unsupported.
        self.dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self.pipe = None
        self.model_id = self.requested_model_id

    # ------------------------------------------------------------------ #
    def load(self) -> "SD15Adapter":
        from diffusers import StableDiffusionPipeline

        candidates = [self.requested_model_id] + [
            m for m in FALLBACK_MODEL_IDS if m != self.requested_model_id
        ]
        last_err: Exception | None = None
        for candidate in candidates:
            try:
                pipe = StableDiffusionPipeline.from_pretrained(
                    candidate,
                    torch_dtype=self.dtype,
                    safety_checker=None,  # research: avoid NSFW false-positives blanking images
                    requires_safety_checker=False,
                )
                pipe = pipe.to(self.device)
                pipe.set_progress_bar_config(disable=True)
                self.pipe = pipe
                self.model_id = candidate
                if candidate != self.requested_model_id:
                    print(
                        f"[bender] '{self.requested_model_id}' unavailable; "
                        f"loaded fallback '{candidate}' instead."
                    )
                return self
            except Exception as err:  # noqa: BLE001 - want to try the next candidate
                last_err = err
                print(f"[bender] could not load '{candidate}': {err}")
        raise RuntimeError(
            f"failed to load any SD1.5 checkpoint from {candidates}. Last error: {last_err}"
        )

    # ------------------------------------------------------------------ #
    def _require_loaded(self):
        if self.pipe is None:
            raise RuntimeError("adapter not loaded; call load() first")
        return self.pipe

    @staticmethod
    def _split_bends(bends: Sequence[Bend]) -> Tuple[List[Bend], List[Bend]]:
        """Partition bends into (representation, activation) lists."""
        rep: List[Bend] = []
        act: List[Bend] = []
        for b in bends:
            if b.kind is BendKind.REPRESENTATION:
                rep.append(b)
            elif b.kind is BendKind.ACTIVATION:
                act.append(b)
            else:  # pragma: no cover - defensive
                raise ValueError(f"unknown bend kind {b.kind!r}")
        return rep, act

    # ------------------------------------------------------------------ #
    # Activation bending (Phase 2)
    # ------------------------------------------------------------------ #
    def enumerate_modules(self) -> List[str]:
        """Return every hookable UNet submodule path (use as ``module_path``)."""
        unet = self._require_loaded().unet
        return [name for name, _ in unet.named_modules() if name]

    def describe_modules(self) -> List[Tuple[str, str]]:
        """Return ``(path, class_name)`` for each hookable UNet submodule."""
        unet = self._require_loaded().unet
        return [(name, type(mod).__name__) for name, mod in unet.named_modules() if name]

    def _resolve_module(self, path: str):
        unet = self._require_loaded().unet
        try:
            return unet.get_submodule(path)
        except AttributeError as err:
            raise ValueError(
                f"UNet has no submodule '{path}'. Use enumerate_modules() to list "
                f"valid paths (e.g. 'down_blocks.1.attentions.0')."
            ) from err

    @contextlib.contextmanager
    def _activation_hooks(
        self, act_bends: Sequence[Bend], total_steps: int, fired_steps: set
    ):
        """Install forward hooks for activation bends + a step counter, then clean up.

        The UNet ``forward_pre_hook`` increments ``step['i']`` once per denoising
        step (0-based). Each module's forward hook applies the activation bends
        targeting it whose schedule fires on the current step.
        """
        if not act_bends:
            yield
            return

        unet = self._require_loaded().unet
        step = {"i": -1}
        handles = []

        def pre_hook(_module, _args):
            step["i"] += 1

        handles.append(unet.register_forward_pre_hook(pre_hook))

        # Group activation bends by their target module path so one hook per
        # module composes all bends on it (in declared order).
        by_module: Dict[str, List[Bend]] = {}
        for b in act_bends:
            by_module.setdefault(b.module_path, []).append(b)

        def make_hook(bends_for_module: List[Bend]):
            def hook(_module, _inputs, output):
                i = step["i"]
                applied = False
                for bend in bends_for_module:
                    if bend.applies_at(i, total_steps):
                        output = _apply_to_output(output, bend.transform)
                        applied = True
                if applied:
                    fired_steps.add(i)
                return output

            return hook

        try:
            for module_path, bends_for_module in by_module.items():
                module = self._resolve_module(module_path)
                handles.append(module.register_forward_hook(make_hook(bends_for_module)))
            yield
        finally:
            for h in handles:
                h.remove()

    # ------------------------------------------------------------------ #
    def generate(
        self,
        prompt: str,
        *,
        seed: int,
        bends: Sequence[Bend] = (),
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        height: int = 512,
        width: int = 512,
        negative_prompt: str | None = None,
    ) -> GenerationResult:
        pipe = self._require_loaded()
        rep_bends, act_bends = self._split_bends(bends)

        generator = torch.Generator(device=self.device).manual_seed(int(seed))

        # Steps where any bend (representation or activation) actually fired.
        # A bend that never fires is almost always a silent failure, so we log it.
        fired_steps: set = set()

        def callback_on_step_end(
            _pipe, step_index: int, _timestep, callback_kwargs: Dict[str, Any]
        ) -> Dict[str, Any]:
            latents = callback_kwargs["latents"]
            applied = False
            for bend in rep_bends:
                if bend.applies_at(step_index, num_inference_steps):
                    latents = bend.apply(latents)
                    applied = True
            if applied:
                fired_steps.add(step_index)
            return {"latents": latents}

        use_callback = len(rep_bends) > 0
        with self._activation_hooks(act_bends, num_inference_steps, fired_steps):
            output = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                generator=generator,
                callback_on_step_end=callback_on_step_end if use_callback else None,
                callback_on_step_end_tensor_inputs=["latents"] if use_callback else None,
            )
        image = output.images[0]

        metadata = self._build_metadata(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            bends=rep_bends + act_bends,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            fired_steps=sorted(fired_steps),
        )
        return GenerationResult(image=image, metadata=metadata)

    # ------------------------------------------------------------------ #
    def _build_metadata(self, **gen) -> Dict[str, Any]:
        pipe = self.pipe
        return {
            "adapter": "sd15",
            "model_id": self.model_id,
            "dtype": str(self.dtype).replace("torch.", ""),
            "scheduler": type(pipe.scheduler).__name__ if pipe is not None else None,
            "prompt": gen["prompt"],
            "negative_prompt": gen["negative_prompt"],
            "seed": gen["seed"],
            "num_inference_steps": gen["num_inference_steps"],
            "guidance_scale": gen["guidance_scale"],
            "height": gen["height"],
            "width": gen["width"],
            "bends": [b.describe() for b in gen["bends"]],
            "applied_steps": gen["fired_steps"],
            "timestamp": _dt.datetime.now().astimezone().isoformat(),
        }
