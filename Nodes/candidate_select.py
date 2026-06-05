"""
candidate_select.py  -- module of the norfmare_nodes pack.

The "director". For one prompt it generates candidates at fresh RANDOM seeds,
asks the connected VLM "extra/duplicated limbs -- yes or no?", and emits the
single winner. Only the winner leaves this node, so the rejects are never saved.

Drive it once per scene with your prompt cycler: set ComfyUI's batch count to your
scene count and one Generate click walks the whole episode (each scene = its own
random-seed reroll-and-pick).

This node SAMPLES internally (it replaces the KSampler + VAEDecode for this stage),
using the standard comfy KSampler path. So:
  * apply your FluxGuidance to the positive conditioning UPSTREAM of this node,
  * set steps / cfg / sampler / scheduler to match your Flux graph,
  * give it an empty latent with BATCH SIZE 1 (the N comes from max_attempts, not
    the latent batch).
If your Flux 2 setup uses a custom sampler chain (SamplerCustomAdvanced etc.)
rather than KSampler, say so and this swaps to SAMPLER/SIGMAS inputs.

Register in __init__.py:
    from .candidate_select import (
        NODE_CLASS_MAPPINGS as _CS_CLASSES,
        NODE_DISPLAY_NAME_MAPPINGS as _CS_NAMES,
    )
    NODE_CLASS_MAPPINGS.update(_CS_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_CS_NAMES)
"""

import random
import numpy as np
import torch
from PIL import Image

import comfy.samplers
import nodes  # provides common_ksampler


def _to_pil(image_hw3):
    arr = (image_hw3.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _is_clean(answer):
    """Question asks 'does it have extra/duplicated limbs?': yes = broken, no = clean."""
    a = answer.strip().lower()
    words = a.split()
    first = words[0] if words else ""
    if first.startswith("no"):
        return True
    if first.startswith("yes"):
        return False
    # ambiguous -> treat as broken so it rerolls (capped by max_attempts)
    return ("no" in words) and ("yes" not in words)


class CandidateSelectNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "vae": ("VAE",),
                "vlm": ("VLM",),
                "expected": ("STRING", {"default": "", "multiline": True}),
                "max_attempts": ("INT", {"default": 4, "min": 1, "max": 32}),
                "keep_first_clean": ("BOOLEAN", {"default": True}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "question": ("STRING", {
                    "default": ("Does this puppet character have any extra or duplicated arms "
                                "or legs, or obviously malformed limbs? Answer only yes or no."),
                    "multiline": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "BOOLEAN", "STRING")
    RETURN_NAMES = ("image", "winning_seed", "is_clean", "report")
    FUNCTION = "run"
    CATEGORY = "Norfmare/Vision"

    def run(self, model, positive, negative, latent, vae, vlm, expected,
            max_attempts, keep_first_clean, steps, cfg, sampler_name, scheduler,
            denoise, question=""):
        if not question.strip():
            question = ("Does this puppet character have any extra or duplicated arms or legs, "
                        "or obviously malformed limbs? Answer only yes or no.")
        context = f"The character should look like: {expected.strip()}. " if expected.strip() else ""
        full_q = context + question

        best_img, best_seed = None, 0       # first candidate = fallback if none clean
        chosen = None
        report = []

        for attempt in range(1, max_attempts + 1):
            seed = random.randint(0, 0xFFFFFFFFFFFF)
            out = nodes.common_ksampler(model, seed, steps, cfg, sampler_name,
                                        scheduler, positive, negative, latent,
                                        denoise=denoise)[0]
            img = vae.decode(out["samples"])[0]          # [H, W, 3]
            answer = vlm.ask(_to_pil(img), full_q)
            clean = _is_clean(answer)
            report.append(f"#{attempt} seed={seed} clean={clean} :: {answer.strip()[:90]}")

            if best_img is None:
                best_img, best_seed = img, seed
            if clean and chosen is None:
                chosen = (img, seed)
                if keep_first_clean:
                    break

        if chosen is not None:
            win_img, win_seed, is_clean = chosen[0], chosen[1], True
        else:
            win_img, win_seed, is_clean = best_img, best_seed, False
            report.append("NONE CLEAN -> best-effort returned; flag a reroll or fix references")

        print("[CandidateSelectNorfmare]\n  " + "\n  ".join(report))
        return (win_img.unsqueeze(0), int(win_seed), bool(is_clean), "\n".join(report))


NODE_CLASS_MAPPINGS = {"CandidateSelectNorfmare": CandidateSelectNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"CandidateSelectNorfmare": "Candidate Select Norfmare"}
