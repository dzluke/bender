"""Phase 1 smoke test / verification.

Generates, with the *same* prompt and seed:
  1. a BASELINE image (no bend), and
  2. a BENT image with a strong representation bend at a mid denoising step,

then verifies the two images are meaningfully different (a bend that produces a
pixel-identical result is almost always a silent failure) and that the PNG +
JSON metadata sidecars were written. Prints where everything landed.

Run with:
    uv run python scripts/smoke_test.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

import bender as nb

OUT_DIR = os.path.join("outputs", "smoke_test")
PROMPT = "a photograph of an astronaut riding a horse"
SEED = 0
STEPS = 50
BEND_AT_STEP = 12  # mid-way through the 30-step denoising loop


def _mean_abs_diff(img_a, img_b) -> float:
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    return float(np.mean(np.abs(a - b)))


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[smoke] transforms available: {nb.available_transforms()}")
    print(f"[smoke] adapters available:   {nb.available_adapters()}")
    print(f"[smoke] loading model + generating baseline (seed={SEED})...")

    baseline = nb.generate(
        prompt=PROMPT, seed=SEED, num_inference_steps=STEPS, bends=[]
    )
    baseline_paths = baseline.save(os.path.join(OUT_DIR, "baseline"))

    # A strong, unambiguous representation bend at a mid step: add a large
    # constant to the latent, which shifts the whole representation.
    strong_bend = nb.make_bend("scalar_add", schedule=[BEND_AT_STEP], value=4.0)
    print(f"[smoke] generating bent image (scalar_add value=4.0 @ step {BEND_AT_STEP})...")
    bent = nb.generate(
        prompt=PROMPT, seed=SEED, num_inference_steps=STEPS, bends=[strong_bend]
    )
    bent_paths = bent.save(os.path.join(OUT_DIR, "bent_scalar_add_step12"))

    diff = _mean_abs_diff(baseline.image, bent.image)
    print(f"[smoke] mean abs pixel difference (0-255 scale): {diff:.3f}")

    # Verify files exist.
    ok_files = all(
        os.path.exists(p)
        for p in (
            baseline_paths["image"],
            baseline_paths["metadata"],
            bent_paths["image"],
            bent_paths["metadata"],
        )
    )

    # Verify the bend actually fired at the requested step.
    fired = bent.metadata.get("applied_steps")
    ok_fired = fired == [BEND_AT_STEP]

    # Verify the images visibly differ.
    ok_diff = diff > 2.0  # comfortably above noise; a no-op would be ~0

    print("\n[smoke] ---- results ----")
    print(f"  baseline image:    {baseline_paths['image']}")
    print(f"  baseline metadata: {baseline_paths['metadata']}")
    print(f"  bent image:        {bent_paths['image']}")
    print(f"  bent metadata:     {bent_paths['metadata']}")
    print(f"  files written:     {'PASS' if ok_files else 'FAIL'}")
    print(f"  bend fired @ {BEND_AT_STEP}:   {'PASS' if ok_fired else f'FAIL (fired={fired})'}")
    print(f"  images differ:     {'PASS' if ok_diff else 'FAIL'} (diff={diff:.3f})")

    passed = ok_files and ok_fired and ok_diff
    print(f"\n[smoke] OVERALL: {'PASS' if passed else 'FAIL'}")
    print(f"[smoke] outputs in: {os.path.abspath(OUT_DIR)}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
