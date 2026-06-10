"""Phase 2 smoke test / verification for ACTIVATION bending.

Hooks a named UNet submodule and scales its output during the forward pass,
then verifies the result differs from an unbent baseline (same prompt + seed)
and that the activation hook fired on the expected steps.

Run with:
    uv run python scripts/activation_smoke_test.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

import bender as nb
from bender.api import get_loaded_adapter

OUT_DIR = os.path.join("outputs", "activation_smoke_test")
PROMPT = "a photograph of an astronaut riding a horse"
SEED = 0
STEPS = 30
MODULE = "mid_block"  # UNetMidBlock2DCrossAttn — always present in SD1.5


def _mean_abs_diff(img_a, img_b) -> float:
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    return float(np.mean(np.abs(a - b)))


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    adapter = get_loaded_adapter("sd15")

    modules = adapter.enumerate_modules()
    print(f"[act-smoke] UNet exposes {len(modules)} hookable submodules")
    print(f"[act-smoke] e.g.: {modules[:6]} ...")
    ok_enum = MODULE in modules
    print(f"[act-smoke] target module '{MODULE}' present: {'PASS' if ok_enum else 'FAIL'}")

    print(f"[act-smoke] generating baseline (no bend, seed={SEED})...")
    baseline = nb.generate(
        prompt=PROMPT, seed=SEED, num_inference_steps=STEPS, bends=[], adapter=adapter
    )
    baseline_paths = baseline.save(os.path.join(OUT_DIR, "baseline"))

    # Strong activation bend: scale the mid-block features by 1.5 on every step.
    act_bend = nb.make_bend(
        "multiply", kind="activation", module_path=MODULE, schedule="all", factor=1.5
    )
    print(f"[act-smoke] generating bent image (multiply x1.5 on '{MODULE}' @ all steps)...")
    bent = nb.generate(
        prompt=PROMPT, seed=SEED, num_inference_steps=STEPS, bends=[act_bend], adapter=adapter
    )
    bent_paths = bent.save(os.path.join(OUT_DIR, "bent_activation_midblock"))

    diff = _mean_abs_diff(baseline.image, bent.image)
    fired = bent.metadata.get("applied_steps")

    ok_files = all(
        os.path.exists(p)
        for p in (baseline_paths["image"], baseline_paths["metadata"],
                  bent_paths["image"], bent_paths["metadata"])
    )
    # schedule="all" -> fires on every denoising iteration: a contiguous range
    # from 0. (The default PNDM scheduler runs num_inference_steps + 1 passes.)
    ok_fired = bool(fired) and fired == list(range(len(fired))) and len(fired) >= STEPS
    ok_diff = diff > 2.0
    ok_kind = bent.metadata["bends"][0]["kind"] == "activation"

    print("\n[act-smoke] ---- results ----")
    print(f"  bent image:     {bent_paths['image']}")
    print(f"  mean abs diff:  {diff:.3f}")
    print(f"  module present: {'PASS' if ok_enum else 'FAIL'}")
    print(f"  files written:  {'PASS' if ok_files else 'FAIL'}")
    print(f"  kind=activation:{'PASS' if ok_kind else 'FAIL'}")
    print(f"  fired all steps:{'PASS' if ok_fired else f'FAIL (fired={fired})'}")
    print(f"  images differ:  {'PASS' if ok_diff else 'FAIL'} (diff={diff:.3f})")

    passed = ok_enum and ok_files and ok_kind and ok_fired and ok_diff
    print(f"\n[act-smoke] OVERALL: {'PASS' if passed else 'FAIL'}")
    print(f"[act-smoke] outputs in: {os.path.abspath(OUT_DIR)}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
