"""
clip_selector_norfmare.py -- norfmare_nodes pack (lives in Nodes/).

Picks the first clip that still needs rendering, based on the state files
VideoGateNorfmare writes under <state_dir>/clip_NNN/state.json. Wire `prompt`
to the sampler's text input, `audio_index` to the audio chunk selector, and
set `state_dir` to the SAME path as the gate's rejects_dir.

AUTO-REQUEUE (the point of the whole rig)
-----------------------------------------
Flip `auto_requeue` on, queue ONE run, walk away. At the start of every run --
before anything expensive or fragile executes -- the selector submits the next
run to ComfyUI's own queue through the local API. Because the successor is
already queued before the render begins, nothing that happens later can starve
the chain: a gate reject spends an attempt and the next run is already waiting;
an upstream crash kills this run and the next run is already waiting. Failed
and rerolled clips cost attempts, never queue budget, because the queue refills
itself.

The chain ends itself. When every clip is settled (or set aside as a crash
loop), the selector raises BEFORE queueing a successor, so the final real
render is followed by one sub-second bookkeeping run and then silence.

It only queues when the pending queue is empty, so manually queued runs still
work exactly as before -- they drain first, and the chain takes over when they
run out. To stop a rolling chain: create an empty file named STOP (or STOP.txt)
in state_dir -- the chain halts after the current render; delete the file to
chain again. (Flipping the widget mid-flight does NOT stop it: the already
queued run carries a snapshot of the graph with the old value.) Alternatively,
clear the pending queue first, then cancel the running job, in that order.

SEED REROLLING ON CHAINED RUNS
------------------------------
The frontend's "randomize" on noise nodes is a UI behavior: it rolls a new
seed each time a human clicks queue, and never travels with an API-submitted
graph. A re-posted snapshot therefore replays the exact seed of the run that
spawned it -- which would make every chained retry a pixel-identical copy of
the take the gate just rejected. So before posting the successor, the chain
deep-copies the snapshot and randomizes every integer input named `seed` or
`noise_seed` on every node. New run, new take. The status line reports how
many seeds were rerolled; linked (wired) seed inputs are left untouched, and
if rerolling fails for any reason the original snapshot is posted rather than
nothing.

END-OF-BATCH REPORT
-------------------
Quality retries per clip are governed by VideoGateNorfmare's own max_attempts
widget; when a clip exhausts them the gate promotes its best-scoring take so
the batch still ends complete. The terminal message (and every run's status)
reports the breakdown: how many clips passed the gate clean, and which clips
were promoted -- each with its best score and attempt count -- plus any clips
set aside by the crash-loop guard. Per-clip detail persists in each
clip_NNN/state.json.

CRASH-LOOP GUARD
----------------
A clip only becomes settled when VideoGateNorfmare says so, and the gate runs
at the END of the graph. If anything upstream raises, the run dies before the
gate writes, the clip stays unsettled, and the selector would pick it forever.
So each dispatch stamps a fingerprint of the gate's state into a selector-owned
corner of state.json; if the selector returns to a clip and the gate's state
has not moved since the last dispatch, that dispatch died mid-graph and the
crash streak grows. At `max_crash_retries` consecutive dead dispatches
(default 3) the clip is set aside, named in every status line and in the final
report. Gate quality-rejects write to state.json and therefore RESET the
streak -- only dispatches the gate never saw count as crashes. 0 disables the
guard. To re-render a skipped clip after fixing the cause, delete its clip_NNN
folder under state_dir.

Prompt format is the same as the Prompt Cycler: each prompt starts with "N."
at the beginning of a line; everything up to the next "N." line is one prompt;
periods inside prompts are fine; numbers don't have to be consecutive.
"""

import os
import json
import copy
import random
import hashlib
import re
import urllib.request
import urllib.error

try:
    import folder_paths
except Exception:  # running outside ComfyUI (tests)
    folder_paths = None

try:
    from comfy.cli_args import args as _comfy_args
except Exception:  # running outside ComfyUI (tests)
    _comfy_args = None


# Key under which this node keeps its bookkeeping inside the gate's state.json.
# The gate round-trips the whole dict on save, so this survives gate writes,
# and the gate never touches it.
_SEL_KEY = "selector"

_STOP_NAMES = ("STOP", "STOP.TXT")

_SEED_KEYS = ("seed", "noise_seed")

_PROMPT_BOUNDARY = re.compile(r"^[ \t]*(\d+)\.[ \t]*", re.MULTILINE)


def _clean_path(p):
    """Strip whitespace and WRAPPING quote pairs only.

    An unpaired quote is part of the path -- Windows folders may legally end
    in an apostrophe. Never strip one side without the other.
    """
    if not p:
        return ""
    p = p.strip()
    while len(p) >= 2 and p[0] == p[-1] and p[0] in ("'", '"'):
        p = p[1:-1].strip()
    return p


def _parse_prompts(text):
    """Parse numbered prompts. Returns list of (number, prompt_text), in the
    order they appear. Continuation lines are folded into single-line prompts.
    """
    if not text:
        return []
    matches = list(_PROMPT_BOUNDARY.finditer(text))
    out = []
    for i, m in enumerate(matches):
        number = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = " ".join(text[start:end].split())
        if body:
            out.append((number, body))
    return out


def _gate_mark(st):
    """Fingerprint of everything in state.json the gate (or anything that is
    not this node) owns. If this is unchanged between two dispatches of the
    same clip, the graph died before the gate ran."""
    visible = {k: v for k, v in (st or {}).items() if k != _SEL_KEY}
    blob = json.dumps(visible, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _promoted_lines(settled_info):
    """Report lines for clips that never passed clean: the gate exhausted its
    attempts and promoted the best-scoring take instead."""
    out = []
    for n, promoted, score, attempts in settled_info:
        if not promoted:
            continue
        s = f"{float(score):.1f}" if isinstance(score, (int, float)) else "n/a"
        a = attempts if attempts is not None else "?"
        out.append(f"              #{n}  best score {s} after {a} attempts")
    return out


def _reseed(api_prompt):
    """Deep-copy the graph snapshot and randomize every integer seed input.

    The frontend's control_after_generate never reaches API-queued runs, so a
    re-posted snapshot would replay the identical seed and every chained retry
    would be a pixel-perfect copy of the rejected take. Returns
    (snapshot, count_of_rerolled_seeds); on any failure returns the original
    snapshot untouched so the chain still continues."""
    try:
        snap = copy.deepcopy(api_prompt)
        n = 0
        for node in snap.values():
            if not isinstance(node, dict):
                continue
            ins = node.get("inputs", {})
            if not isinstance(ins, dict):
                continue
            for key in _SEED_KEYS:
                v = ins.get(key)
                if isinstance(v, int) and not isinstance(v, bool):
                    ins[key] = random.randint(0, 2 ** 63 - 1)
                    n += 1
        return snap, n
    except Exception:
        return api_prompt, 0


def _gate_rejects_dirs(api_prompt):
    """Raw rejects_dir value of every VideoGateNorfmare node in the run's own
    graph snapshot. Converted-to-input (linked) values arrive as lists and are
    skipped -- they cannot be resolved here."""
    out = []
    if not isinstance(api_prompt, dict):
        return out
    for node in api_prompt.values():
        if isinstance(node, dict) and node.get("class_type") == "VideoGateNorfmare":
            v = node.get("inputs", {}).get("rejects_dir")
            if isinstance(v, str):
                out.append(v)
    return out


# ---------------------------------------------------------------- server I/O
# Kept as module functions so tests can stub them.

def _server_url():
    port = 8188
    try:
        if _comfy_args is not None and getattr(_comfy_args, "port", None):
            port = int(_comfy_args.port)
    except Exception:
        pass
    return f"http://127.0.0.1:{port}"


def _pending_count(base_url):
    """Number of runs waiting in the queue (NOT counting the one executing).
    Returns None if the queue can't be read."""
    try:
        with urllib.request.urlopen(base_url + "/queue", timeout=5) as r:
            q = json.loads(r.read().decode("utf-8"))
        return len(q.get("queue_pending", []))
    except Exception:
        return None


def _post_prompt(base_url, api_prompt):
    """Submit one run of the given API-format graph to this server's queue."""
    data = json.dumps({"prompt": api_prompt}).encode("utf-8")
    req = urllib.request.Request(
        base_url + "/prompt", data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


class ClipSelectorNorfmare:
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
            },
            "optional": {
                "max_crash_retries": ("INT", {
                    "default": 3, "min": 0, "max": 99,
                    "tooltip": "Skip a clip after this many consecutive dispatches that died before the gate could judge them (crash loop). Gate quality-rejects do NOT count. 0 = never skip.",
                }),
                "auto_requeue": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Queue ONE run and the chain sustains itself: each run queues its successor (with freshly rerolled seeds) before rendering, and the chain ends on its own when every clip is settled or skipped. Only queues when the pending queue is empty. Create a STOP (or STOP.txt) file in state_dir to halt a rolling chain.",
                }),
            },
            "hidden": {
                "api_prompt": "PROMPT",
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT", "STRING", "INT", "STRING")
    RETURN_NAMES = ("prompt", "clip_number", "audio_index", "number_text",
                    "total_clips", "status")
    FUNCTION = "select"
    CATEGORY = "Norfmare/text"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # State changes on disk between runs; never serve a cached result.
        return float("NaN")

    # ------------------------------------------------------------------ state

    def _base_dir(self, state_dir):
        d = _clean_path(state_dir)
        if not d:
            root = folder_paths.get_output_directory() if folder_paths else "output"
            d = os.path.join(root, "norfmare_video_gate")
        return d

    def _state_path(self, base, clip_number):
        return os.path.join(base, f"clip_{int(clip_number):03d}", "state.json")

    def _is_settled(self, base, clip_number):
        p = self._state_path(base, clip_number)
        if not os.path.isfile(p):
            return False, None
        try:
            with open(p, "r", encoding="utf-8") as f:
                st = json.load(f)
        except Exception:
            # Unreadable state -> treat as not settled and render it again.
            return False, None
        return bool(st.get("settled")), st

    def _crash_streak(self, st):
        """How many consecutive dispatches of this clip have died before the
        gate could write anything. Derived, not stored blindly: the stored
        streak only advances when the gate's fingerprint is frozen."""
        if not st:
            return 0
        sel = st.get(_SEL_KEY) or {}
        last_mark = sel.get("last_mark")
        if last_mark is None:
            return 0
        if last_mark == _gate_mark(st):
            return int(sel.get("crash_streak", 0)) + 1
        return 0  # the gate moved since our last dispatch -> not a crash loop

    def _record_dispatch(self, base, number, st, streak):
        """Stamp this dispatch into state.json before the render starts, so a
        crash still leaves evidence. Atomic write; preserves all gate keys.

        Also seeds the gate's baseline keys whenever the ledger is created or
        found incomplete: VideoGateNorfmare indexes state["attempts"] directly,
        assuming any existing state.json was written by itself. A selector-made
        file without that key crashes the gate at the END of a finished render
        (KeyError: 'attempts') -- a full render burned on a bookkeeping miss.
        Seeding attempts/settled keeps the gate's contract intact and heals
        partial ledgers left by earlier selector versions. setdefault never
        overwrites real gate values."""
        clip_dir = os.path.join(base, f"clip_{int(number):03d}")
        st = dict(st or {})
        st.setdefault("attempts", 0)
        st.setdefault("settled", False)
        sel = dict(st.get(_SEL_KEY) or {})
        sel["dispatches"] = int(sel.get("dispatches", 0)) + 1
        sel["crash_streak"] = int(streak)
        sel["last_mark"] = _gate_mark(st)
        st[_SEL_KEY] = sel
        path = os.path.join(clip_dir, "state.json")
        tmp = path + ".tmp"
        try:
            os.makedirs(clip_dir, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f, indent=2)
            os.replace(tmp, path)
        except OSError as e:
            # Fail open: worse bookkeeping beats a blocked render.
            print(f"[ClipSelector] WARNING could not record dispatch for clip {number}: {e}")
        return st

    # ---------------------------------------------------------------- requeue

    def _stop_file_present(self, base):
        try:
            return any(f.upper() in _STOP_NAMES for f in os.listdir(base))
        except OSError:
            return False

    def _maybe_requeue(self, base, auto_requeue, api_prompt):
        """Queue the successor run BEFORE this run renders. Returns a short
        note for the status line. Never raises: a failed requeue must not
        block the render in front of it."""
        if not auto_requeue:
            return "chain off"
        if self._stop_file_present(base):
            print(f"[ClipSelector] STOP file present in {base} -- chain halts "
                  f"after this run. Delete it to chain again.")
            return "chain HALTED by STOP file"
        if not api_prompt:
            print("[ClipSelector] WARNING auto_requeue is on but ComfyUI did "
                  "not provide the hidden PROMPT input; cannot self-queue. "
                  "Queue runs manually.")
            return "chain FAILED (no api prompt)"
        url = _server_url()
        pending = _pending_count(url)
        if pending is not None and pending > 0:
            return f"chain idle ({pending} pending)"
        snap, reseeded = _reseed(api_prompt)
        try:
            _post_prompt(url, snap)
            plural = "" if reseeded == 1 else "s"
            return f"chain queued next run ({reseeded} seed{plural} rerolled)"
        except Exception as e:
            print(f"[ClipSelector] WARNING auto-requeue failed ({e}) -- this "
                  f"run still renders, but queue the next runs manually.")
            return "chain FAILED (see console)"

    # ----------------------------------------------------------------- select

    def select(self, prompts, state_dir, max_crash_retries=3,
               auto_requeue=False, api_prompt=None):
        parsed = _parse_prompts(prompts)
        if not parsed:
            raise ValueError(
                "ClipSelectorNorfmare: no prompts found. Each prompt must start "
                "with 'N.' at the beginning of a line."
            )
        base = self._base_dir(state_dir)

        # ---- split-brain guard --------------------------------------------
        # Twice in one week the gate and this node ended up on different
        # state folders (one widget blank -> silent fallback), the gate
        # settled clips where the selector never looked, and every finished
        # clip burned its full retry budget before being mislabeled a crash
        # loop. The run's own graph snapshot carries the gate's widget, so
        # verify the contract BEFORE anything renders: fail in a fifth of a
        # second, not in five renders.
        for raw in _gate_rejects_dirs(api_prompt):
            gate_base = self._base_dir(raw)
            if (os.path.normcase(os.path.normpath(gate_base))
                    != os.path.normcase(os.path.normpath(base))):
                raise RuntimeError(
                    "[ClipSelector] state_dir and VideoGateNorfmare's "
                    "rejects_dir point at DIFFERENT folders. The gate would "
                    "settle clips where this node never looks, and every clip "
                    "would burn its full retry budget before being mislabeled "
                    "a crash loop.\n"
                    f"            selector state_dir -> {base}\n"
                    f"            gate rejects_dir   -> {gate_base}\n"
                    "            Make the two widgets byte-identical "
                    "(copy one, paste into the other), re-save the workflow, "
                    "then requeue."
                )

        total = len(parsed)
        cap = max(0, int(max_crash_retries))

        chosen = None            # (pos, number, text, st, streak)
        settled_count = 0
        settled_info = []        # [(number, promoted, best_score, attempts)]
        skipped = []             # [(number, streak), ...]

        for pos, (number, text) in enumerate(parsed):
            settled, st = self._is_settled(base, number)
            if settled:
                settled_count += 1
                settled_info.append((number, bool(st.get("promoted")),
                                     st.get("best_score"), st.get("attempts")))
                continue
            streak = self._crash_streak(st)
            if cap and streak >= cap:
                skipped.append((number, streak))
                continue
            if chosen is None:
                chosen = (pos, number, text, st, streak)

        plines = _promoted_lines(settled_info)
        clean_n = settled_count - len(plines)
        breakdown = f"\n            {clean_n} passed the gate clean"
        if plines:
            breakdown += (f"; {len(plines)} promoted after exhausting their "
                          f"attempts (best take saved):\n" + "\n".join(plines))

        # Done conditions raise BEFORE any requeue -- this is what ends the
        # chain: the final bookkeeping run stops here and queues nothing.
        if chosen is None:
            if skipped:
                nums = [n for n, _ in skipped]
                raise RuntimeError(
                    f"[ClipSelector] {settled_count}/{total} clips settled; "
                    f"{len(skipped)} skipped after {cap} consecutive dispatches "
                    f"with no gate write in the state folder (crash loop): {nums}.{breakdown}\n"
                    f"            Fix the cause, then delete those clip_NNN "
                    f"folders under {base} to re-render them."
                )
            raise RuntimeError(
                f"[ClipSelector] all {total} clips settled -- nothing left to "
                f"render.{breakdown}\n            Delete a clip_NNN folder under "
                f"{base} to redo that clip."
            )

        pos, number, text, st, streak = chosen
        st = self._record_dispatch(base, number, st, streak)
        chain_note = self._maybe_requeue(base, auto_requeue, api_prompt)
        sel = st.get(_SEL_KEY, {})
        gate_attempt = int(st.get("attempts", 0)) + 1

        cap_txt = str(cap) if cap else "off"
        settled_txt = f"{settled_count}/{total} settled"
        if plines:
            settled_txt += f" ({len(plines)} promoted)"
        skip_txt = ""
        if skipped:
            skip_txt = f" | skipped (crash loop): {[n for n, _ in skipped]}"
        line = (f"[ClipSelector] clip {pos + 1}/{total} (#{number}) "
                f"attempt {gate_attempt} | dispatch {sel.get('dispatches', '?')}, "
                f"crash streak {streak}/{cap_txt} | "
                f"{settled_txt}{skip_txt} | {chain_note} "
                f"-> {text[:80]}...")
        print(line)

        status = (f"clip #{number} ({pos + 1}/{total}) | gate attempt {gate_attempt} | "
                  f"dispatch {sel.get('dispatches', '?')} | crash streak {streak}/{cap_txt}\n"
                  f"{settled_txt}{skip_txt}\n{chain_note}")

        return (text, int(number), int(number) - 1, str(number), int(total), status)


NODE_CLASS_MAPPINGS = {"ClipSelectorNorfmare": ClipSelectorNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"ClipSelectorNorfmare": "Clip Selector Norfmare"}
