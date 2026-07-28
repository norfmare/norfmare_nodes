"""
norfmare_clip_selector.py  -- module of the norfmare_nodes pack.

Clip Selector Norfmare: replaces PromptCycler as the thing that decides which
clip a queue run works on.

THE PROBLEM IT SOLVES
  PromptCycler and FolderAudioLoader each keep their own counter and step
  forward every time they execute -- which is before the clip has been
  sampled, let alone judged. So a failed clip cannot be retried immediately:
  by the time VideoGate says "bad", both counters have already moved on.

  This node inverts that. It does not count. It reads the state files
  VideoGate writes and returns the LOWEST clip that is not settled yet.

    clip 5 fails  -> next run returns clip 5 again (same prompt, same audio,
                     new seed, because RandomNoise is on randomize)
    clip 5 passes -> settled -> next run returns clip 6
    clip 5 fails 5x -> VideoGate promotes the best attempt and settles it
                     -> next run returns clip 6

  So the queue does not advance past a broken clip until it is fixed or has
  used up its attempts, which is what was asked for.

  One number drives everything: the prompt, the audio index and the save
  filename. There are no longer three independent counters that can drift
  apart when a run is interrupted.

WHEN EVERYTHING IS DONE
  Once every clip is settled, this node blocks execution instead of looping
  back to clip 1. Leftover queued runs cost about a second each.
  To redo a clip, delete its clip_NNN folder under state_dir.

WIRING
  prompt        -> CharacterRouterNorfmare.prompt_text, CLIPTextEncode.text,
                   VideoGateNorfmare.prompt
  clip_number   -> VideoGateNorfmare.clip_id
  audio_index   -> FolderAudioLoader.index   (set that node's mode to "manual")
  number_text   -> NumberedVideoSaverNorfmare.specific_numbers
                   (set that node's use_specific_numbers to True)

  state_dir MUST be the same path as VideoGateNorfmare's rejects_dir.

NOTES
  - audio_index is the clip's POSITION in the prompt list (0-based), so
    prompt #1 pairs with the first audio file in the folder, and so on.
  - clip_number is the prompt's own number (the "N." in the list), matching
    the clip_NNN folders VideoGate already writes.
  - No changes to media_nodes.py or audio_nodes.py are needed.
"""

import json
import os
import re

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

# Use the pack's own prompt parser so parsing is identical to PromptCycler.
try:
    from .helpers import _parse_prompts
except Exception:
    def _parse_prompts(text):
        out, num, buf = [], None, []
        for line in (text or "").splitlines():
            m = re.match(r"\s*(\d+)\s*[.)]\s*(.*)$", line)
            if m:
                if num is not None:
                    out.append((num, "\n".join(buf).strip()))
                num, buf = int(m.group(1)), [m.group(2)]
            elif num is not None:
                buf.append(line)
        if num is not None:
            out.append((num, "\n".join(buf).strip()))
        return out


def _parse_target_numbers(text):
    """Loose list -> [ints], keeping order. 'Clip 4, clip_0009, 15' -> [4, 9, 15].
    Splits on commas, semicolons, whitespace and newlines; takes the trailing
    integer of each token; tokens without digits are skipped."""
    out = []
    for token in re.split(r"[,;\s]+", text or ""):
        token = token.strip()
        if not token:
            continue
        m = re.search(r"(\d+)\s*$", token)
        if m:
            out.append(int(m.group(1)))
    return out


class ClipSelectorNorfmare:
    # counter for targeted-regen mode, keyed by the regenerate-list string
    _regen_counters = {}
    _regen_latch = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts": ("STRING", {
                    "default": "1. First prompt goes here.\n2. Second prompt.",
                    "multiline": True,
                    "tooltip": "Numbered prompts, same format as Prompt Cycler. Each starts with 'N.' at the start of a line.",
                }),
                "state_dir": ("STRING", {
                    "default": "",
                    "tooltip": "MUST match VideoGateNorfmare's rejects_dir.",
                }),
                # --- targeted regeneration (post-production) ---
                # Leave EMPTY for normal auto mode. Put clip numbers here to
                # redo just those clips, once each, overwriting in place, with
                # NO judging and NO retries. Prompt N and audio N follow clip N.
                "regenerate": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "e.g. 4, 9, 15   (empty = normal mode)",
                    "tooltip": "Comma/space/newline separated clip numbers to force-regenerate and overwrite. Empty = normal gated mode. 'Clip 4', 'clip_0004' and '4' all mean 4.",
                }),
                "regen_reset": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Flip OFF -> ON to restart the regenerate list from its first entry on the next run.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT", "STRING", "INT", "STRING", "BOOLEAN")
    RETURN_NAMES = ("prompt", "clip_number", "audio_index", "number_text",
                    "total_clips", "status", "bypass_gate")
    FUNCTION = "select"
    CATEGORY = "Norfmare/text"

    @classmethod
    def IS_CHANGED(cls, prompts, state_dir, regenerate="", regen_reset=False):
        # State (and the regen counter) change between runs; never cache.
        return float("NaN")

    def _base_dir(self, state_dir):
        d = (state_dir or "").strip().strip('"').strip("'")
        if not d:
            root = folder_paths.get_output_directory() if folder_paths else "output"
            d = os.path.join(root, "norfmare_video_gate")
        return d

    def _is_settled(self, base, clip_number):
        p = os.path.join(base, f"clip_{int(clip_number):03d}", "state.json")
        if not os.path.isfile(p):
            return False, None
        try:
            with open(p, "r", encoding="utf-8") as f:
                st = json.load(f)
        except Exception:
            # Unreadable state -> treat as not settled and render it again.
            return False, None
        return bool(st.get("settled")), st

    def _blocked_tuple(self, msg):
        print(msg)
        if ExecutionBlocker is not None:
            b = ExecutionBlocker(None)
            return (b, b, b, b, b, b, b)
        raise RuntimeError(msg)

    def select(self, prompts, state_dir, regenerate="", regen_reset=False):
        parsed = _parse_prompts(prompts)
        if not parsed:
            raise ValueError(
                "ClipSelectorNorfmare: no prompts found. Each prompt must start "
                "with 'N.' at the beginning of a line."
            )
        total = len(parsed)
        # map clip number -> (position, text) for lookups in both modes
        by_number = {num: (pos, text) for pos, (num, text) in enumerate(parsed)}

        targets = _parse_target_numbers(regenerate)

        # ================= TARGETED REGENERATION (mode B) =================
        # Force-regenerate the listed clips, once each, overwrite in place,
        # NO judging, NO retries. Advances via its own counter because there
        # is no gate verdict to advance it. One counter, one node -> prompt
        # and audio cannot drift apart.
        if targets:
            missing = [n for n in targets if n not in by_number]
            if missing:
                raise ValueError(
                    "ClipSelectorNorfmare: regenerate lists clip number(s) "
                    f"{missing} that are not in the prompt list (present: "
                    f"{sorted(by_number)}).")

            import hashlib
            key = hashlib.sha256(("|".join(map(str, targets))).encode()).hexdigest()[:16]

            # reset latch: OFF->ON restarts the list
            prev = ClipSelectorNorfmare._regen_latch.get(key, False)
            fired = bool(regen_reset) and not prev
            ClipSelectorNorfmare._regen_latch[key] = bool(regen_reset)

            pos = 0 if (fired or key not in ClipSelectorNorfmare._regen_counters) \
                else ClipSelectorNorfmare._regen_counters[key]

            if pos >= len(targets):
                return self._blocked_tuple(
                    f"[ClipSelector] regenerate list done ({len(targets)} clip(s) "
                    f"re-rendered). Flip regen_reset OFF->ON, or edit the list, to "
                    f"run it again. Clear the field for normal mode.")

            number = targets[pos]
            clip_pos, text = by_number[number]
            ClipSelectorNorfmare._regen_counters[key] = pos + 1

            status = (f"REGEN {pos + 1}/{len(targets)} clip #{number} "
                      f"(overwrite, no judging)")
            preview = text[:80] + ("..." if len(text) > 80 else "")
            print(f"[ClipSelector] {status} -> {preview}")
            # bypass_gate = True  ->  gate saves without judging or requeue
            return (text, int(number), int(clip_pos), str(int(number)),
                    int(total), status, True)

        # ===================== NORMAL GATED MODE ==========================
        base = self._base_dir(state_dir)
        chosen_pos = None
        settled_count = 0
        for pos, (number, _text) in enumerate(parsed):
            settled, _st = self._is_settled(base, number)
            if settled:
                settled_count += 1
            elif chosen_pos is None:
                chosen_pos = pos

        if chosen_pos is None:
            return self._blocked_tuple(
                f"[ClipSelector] all {total} clips settled -- nothing left to "
                f"render.\n            Delete a clip_NNN folder under {base} "
                f"to redo that clip.")

        number, text = parsed[chosen_pos]
        _settled, st = self._is_settled(base, number)
        attempt = int(st.get("attempts", 0)) + 1 if st else 1

        status = (f"clip {chosen_pos + 1}/{total} (#{number}) attempt {attempt} "
                  f"| {settled_count}/{total} settled")
        preview = text[:80] + ("..." if len(text) > 80 else "")
        print(f"[ClipSelector] {status} -> {preview}")

        return (text, int(number), int(chosen_pos), str(int(number)),
                int(total), status, False)


NODE_CLASS_MAPPINGS = {"ClipSelectorNorfmare": ClipSelectorNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"ClipSelectorNorfmare": "Clip Selector (Norfmare)"}
