"""
norfmare_clip_skip.py  -- module of the norfmare_nodes pack.

Clip Settled Skip Norfmare: aborts a queue item BEFORE sampling if VideoGate
has already settled that clip.

WHY THIS EXISTS
  VideoGateNorfmare sits at the end of the graph, so it can only block the
  save -- the expensive LTX sampling has already happened by then. On a
  second pass over a 21-clip batch that means re-rendering every good clip
  (~5 min each) just to throw it away.

  This node sits BEFORE the sampler, on the latent line. It reads the same
  state.json VideoGate writes. If the clip is settled, it blocks, and the
  queue item finishes in about a second instead of five minutes.

WHY IT DOES NOT DESYNC THE CYCLERS
  PromptCycler and FolderAudioLoader are upstream of this node, so they
  still advance exactly once per queue item, exactly as they do now.
  Prompt N stays paired with audio N. This node only prevents the
  *sampler* from running -- it never changes what the cyclers do.

  This is why the skip is done here rather than by teaching PromptCycler to
  jump ahead: a cycler that skips would advance the prompt without
  advancing the audio, and the two would drift apart.

WIRING
  LTXVConcatAVLatent --> [Clip Settled Skip] --> SamplerCustomAdvanced.latent_image
  PromptCycler.prompt_number --> clip_id
  rejects_dir: the SAME path set on VideoGateNorfmare (must match exactly,
  or this node reads a different folder and skips nothing).

Set enabled=False to force a full re-render of everything regardless of state.

Register in __init__.py:
    from .norfmare_clip_skip import (
        NODE_CLASS_MAPPINGS as _CS_CLASSES,
        NODE_DISPLAY_NAME_MAPPINGS as _CS_NAMES,
    )
    NODE_CLASS_MAPPINGS.update(_CS_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_CS_NAMES)
"""

import json
import os

try:
    import folder_paths
except Exception:
    folder_paths = None

ExecutionBlocker = None
for _mod in ("comfy_execution.graph", "comfy.graph"):
    try:
        ExecutionBlocker = __import__(_mod, fromlist=["ExecutionBlocker"]).ExecutionBlocker
        break
    except Exception:
        pass


class ClipSettledSkipNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "clip_id": ("INT", {"forceInput": True}),
                "rejects_dir": ("STRING", {"default": ""}),
                "enabled": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "check"
    CATEGORY = "Norfmare/Vision"

    @classmethod
    def IS_CHANGED(cls, *a, **k):
        # State changes on disk between runs, so never serve a cached result.
        return float("nan")

    def check(self, latent, clip_id, rejects_dir, enabled):
        if not enabled:
            print(f"[ClipSkip] clip {clip_id}: skip disabled, rendering")
            return (latent,)

        d = rejects_dir.strip()
        if not d:
            root = folder_paths.get_output_directory() if folder_paths else "output"
            d = os.path.join(root, "norfmare_video_gate")
        state_path = os.path.join(d, f"clip_{int(clip_id):03d}", "state.json")

        if not os.path.isfile(state_path):
            print(f"[ClipSkip] clip {clip_id}: no state yet, rendering")
            return (latent,)

        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception as e:
            # Never block on a read error -- rendering is the safe default.
            print(f"[ClipSkip] clip {clip_id}: state unreadable ({e}), rendering")
            return (latent,)

        if not state.get("settled"):
            print(f"[ClipSkip] clip {clip_id}: attempt "
                  f"{int(state.get('attempts', 0)) + 1}, rendering")
            return (latent,)

        msg = (f"[ClipSkip] clip {clip_id}: already settled "
               f"(attempt {state.get('best_attempt')}, "
               f"score {state.get('best_score')}) -- SKIPPING render.\n"
               f"           Delete {os.path.dirname(state_path)} to redo it.")
        print(msg)
        if ExecutionBlocker is not None:
            return (ExecutionBlocker(None),)
        raise RuntimeError(msg)


NODE_CLASS_MAPPINGS = {"ClipSettledSkipNorfmare": ClipSettledSkipNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"ClipSettledSkipNorfmare": "Clip Settled Skip Norfmare"}
