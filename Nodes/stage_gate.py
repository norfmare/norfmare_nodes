"""
stage_gate.py  -- module of the norfmare_nodes pack.

A staging barrier for a single one-click workflow. Drop one between two stages
(Flux -> Qwen, Qwen -> LTX). It passes its input straight through, but as it runs
it unloads every loaded model and clears the VRAM cache -- so the next stage's
model loads into a clean card.

Because the data flows THROUGH the gate, ComfyUI executes the stages in order on a
single Queue (Generate) click, and the unload lands after stage N finishes and
before stage N+1's model loads. Result: one Generate click, stages run in
sequence, only one model resident at a time (fits 12 GB), each model loads once.

Wiring: <stage 1 image>  ->  Stage Gate  ->  <stage 2 input>
        <stage 2 image>  ->  Stage Gate  ->  <stage 3 input>

Register in __init__.py like the others:

    from .stage_gate import (
        NODE_CLASS_MAPPINGS as _SG_CLASSES,
        NODE_DISPLAY_NAME_MAPPINGS as _SG_NAMES,
    )
    NODE_CLASS_MAPPINGS.update(_SG_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_SG_NAMES)
"""

import comfy.model_management as mm


class AnyType(str):
    """Socket type that matches any other type, so the gate can sit in any link."""
    def __ne__(self, other):
        return False


ANY = AnyType("*")


class StageGateNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "passthrough": (ANY, {}),
            },
            "optional": {
                "label": ("STRING", {"default": "stage"}),
                "unload_models": ("BOOLEAN", {"default": True}),
                "clear_cache": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("passthrough",)
    FUNCTION = "gate"
    CATEGORY = "Norfmare/Staging"
    DESCRIPTION = ("Passes input through while unloading models and clearing VRAM, so the "
                   "next stage loads into a clean card. Place one at each stage boundary.")

    def gate(self, passthrough, label="stage", unload_models=True, clear_cache=True):
        if unload_models:
            mm.unload_all_models()
        if clear_cache:
            mm.soft_empty_cache()
        print(f"[StageGateNorfmare] '{label}': models unloaded, VRAM cleared")
        return (passthrough,)


NODE_CLASS_MAPPINGS = {"StageGateNorfmare": StageGateNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"StageGateNorfmare": "Stage Gate Norfmare"}
