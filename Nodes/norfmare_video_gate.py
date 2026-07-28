"""
norfmare_video_gate.py  -- module of the norfmare_nodes pack.  (v2, self-loading)

Video Gate Norfmare: judges the first N seconds of a generated clip and gates
the save.

v2 CHANGE -- WHY THIS EXISTS:
  v1 took a VLM input from VLMJudgeNorfmare. That loader runs at the START of
  the graph and keeps the model resident for the whole run, so ~7 GB of RAM
  (fp32) or ~2-4 GB of VRAM sat occupied while LTX was sampling. On a tight
  machine that pushes the sampler into paging and it crawls or stalls.

  v2 loads the model ITSELF, after the frames already exist, judges, and then
  frees it before returning. Nothing is resident while LTX is working.
  The VLM input socket is gone -- delete the loader node from the graph.

  Cost of this: the model is loaded from disk once per clip (~10-30 s once the
  OS file cache is warm). That is small next to a full LTX render, and it is
  the price of not holding memory during sampling.

Behaviour per clip (keyed on clip_id = PromptCycler's prompt_number):

  PASS  -> frames flow through to the saver, clip marked settled.
           Any later run of the same clip is BLOCKED so it is never
           saved twice (delete the clip's state folder to force a redo).
  FAIL  -> the save is blocked (nothing written by the saver), the
           candidate is archived as best-so-far if it beats the previous
           best, and the attempt counter ticks up.
  FAIL on attempt == max_attempts
        -> the best candidate across all attempts is loaded back and
           emitted to the saver, so the clip always ends with something.

One sampling run = one attempt. No parallel generation, no preemptive reroll.
Re-queue the workflow to spend another attempt on clips that failed.

Free pre-checks (no model load at all): frozen-clip and glitch-explosion
detection via frame differencing. Either one is an instant fail, and on that
path the VLM is never loaded.

State layout (rejects_dir, default <ComfyUI output>/norfmare_video_gate):
    clip_047/state.json           attempts, scores, settled flag
    clip_047/best_frames/*.png    best-so-far candidate (failing clips only)
    clip_047/audit/*.jpg          judged frames, score in the filename
    clip_047/report_a3.txt        full judge report per attempt

Needs (same as vlm_judge.py): transformers, einops, accelerate.

Register in __init__.py:
    from .norfmare_video_gate import (
        NODE_CLASS_MAPPINGS as _VG_CLASSES,
        NODE_DISPLAY_NAME_MAPPINGS as _VG_NAMES,
    )
    NODE_CLASS_MAPPINGS.update(_VG_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_VG_NAMES)
"""

import gc
import json
import os
import re
import shutil
import time
import urllib.request

import numpy as np
import torch
from PIL import Image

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

# ---------------------------------------------------------------- tunables
JUDGE_MAX_SIDE = 512
AUDIT_MAX_SIDE = 512
FROZEN_MEAN_DIFF = 0.0012
FROZEN_MAX_DIFF = 0.0035
GLITCH_MAX_DIFF = 0.28
PROMPT_CLIP_CHARS = 300
CUDA_HEADROOM_BYTES = 5 * 1024 ** 3   # free VRAM required before trying cuda
# --------------------------------------------------------------------------


# =============================================================== transient VLM
class _TransientVLM:
    """Loads a VLM, answers questions, then releases everything.

    Deliberately NOT cached. The whole point of v2 is that nothing survives
    past the judging burst.
    """

    def __init__(self, model_id, device, precision, revision=""):
        self.model = None
        self.tok = None
        self.model_id = model_id
        self.device = self._resolve_device(device)
        self.dtype, self.precision_name = self._resolve_dtype(precision, self.device)
        self.revision = (revision or "").strip()

    # -- placement ---------------------------------------------------------
    @staticmethod
    def _resolve_device(device):
        if device == "cpu":
            return "cpu"
        if not torch.cuda.is_available():
            print("[VideoGate] cuda requested but unavailable -> cpu")
            return "cpu"
        if device == "auto":
            try:
                free, _total = torch.cuda.mem_get_info()
            except Exception:
                free = 0
            if free < CUDA_HEADROOM_BYTES:
                print(f"[VideoGate] only {free / 1024**3:.1f} GB VRAM free -> judging on cpu")
                return "cpu"
        return "cuda"

    @staticmethod
    def _resolve_dtype(precision, device):
        if device == "cpu" and precision == "fp16":
            # fp16 matmul on CPU is slow or unsupported on many builds;
            # bf16 is the same footprint and actually works.
            print("[VideoGate] fp16 on cpu -> using bf16 instead")
            precision = "bf16"
        return ({"fp16": torch.float16,
                 "bf16": torch.bfloat16,
                 "fp32": torch.float32}[precision], precision)

    # -- lifecycle ---------------------------------------------------------
    def load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = {"trust_remote_code": True, "torch_dtype": self.dtype}
        tkw = {"trust_remote_code": True}
        if self.revision:
            kw["revision"] = self.revision
            tkw["revision"] = self.revision
        try:
            model = AutoModelForCausalLM.from_pretrained(self.model_id, **kw)
            self.tok = AutoTokenizer.from_pretrained(self.model_id, **tkw)
            self.model = model.to(self.device).eval()
        except torch.cuda.OutOfMemoryError:
            print("[VideoGate] OOM loading judge on cuda -> retrying on cpu")
            self.free()
            self.device = "cpu"
            self.dtype, self.precision_name = self._resolve_dtype(
                self.precision_name, "cpu")
            return self.load()
        print(f"[VideoGate] judge loaded: {self.model_id} "
              f"({self.precision_name}) on {self.device}")
        return self

    def free(self):
        self.model = None
        self.tok = None
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def __enter__(self):
        return self.load()

    def __exit__(self, *exc):
        self.free()
        print("[VideoGate] judge unloaded, memory released")
        return False

    # -- inference ---------------------------------------------------------
    @torch.no_grad()
    def encode(self, pil_image):
        """Encode the image ONCE so several questions can reuse it.

        The vision tower is the expensive half of a VQA pass. Asking two
        questions with two ask() calls encodes the same frame twice; this
        halves that. Returns None if the model has no separate encoder,
        in which case ask_enc() falls back to plain ask().
        """
        m = self.model
        if m is None or not hasattr(m, "encode_image"):
            return None
        try:
            return m.encode_image(pil_image)
        except Exception:
            return None

    @torch.no_grad()
    def ask_enc(self, enc, pil_image, question):
        """Ask against a pre-encoded image, falling back to raw ask()."""
        m = self.model
        if enc is not None and m is not None:
            if hasattr(m, "query"):
                try:
                    return str(m.query(enc, question)["answer"])
                except Exception:
                    pass
            if hasattr(m, "answer_question"):
                try:
                    return str(m.answer_question(enc, question, self.tok))
                except Exception:
                    pass
        return self.ask(pil_image, question)

    @torch.no_grad()
    def ask(self, pil_image, question):
        m = self.model
        if m is None:
            return "error: model not loaded"
        if hasattr(m, "query"):
            try:
                return str(m.query(pil_image, question)["answer"])
            except Exception:
                pass
        if hasattr(m, "answer_question") and hasattr(m, "encode_image"):
            try:
                enc = m.encode_image(pil_image)
                return str(m.answer_question(enc, question, self.tok))
            except Exception:
                pass
        try:
            msgs = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": question}]}]
            prompt = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.tok(images=pil_image, text=prompt,
                              return_tensors="pt").to(self.device)
            out = m.generate(**inputs, max_new_tokens=32)
            return str(self.tok.batch_decode(out, skip_special_tokens=True)[0])
        except Exception as e:
            return f"error: {e}"


# =============================================================== small helpers
def _tensor_frame_to_pil(frame, max_side):
    arr = np.clip(frame.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    w, h = img.size
    m = max(w, h)
    if m > max_side:
        s = max_side / m
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    return img


def _parse_score(text):
    m = re.search(r"(\d+(?:\.\d+)?)", str(text))
    if not m:
        return None
    try:
        return max(0.0, min(10.0, float(m.group(1))))
    except ValueError:
        return None


def _is_yes(text):
    return bool(re.match(r"^\W*yes\b", str(text).strip(), re.IGNORECASE))



def _write_summary(base):
    """Rewrite _REPORT.txt at the root of the state folder: one line per clip."""
    try:
        clips = sorted(d for d in os.listdir(base)
                       if d.startswith("clip_") and
                       os.path.isdir(os.path.join(base, d)))
    except Exception:
        return
    rows, settled, promoted, pending = [], 0, 0, 0
    for d in clips:
        try:
            with open(os.path.join(base, d, "state.json"), "r", encoding="utf-8") as f:
                st = json.load(f)
        except Exception:
            continue
        num = d.replace("clip_", "")
        att = int(st.get("attempts", 0))
        best = st.get("best_score")
        best_s = f"{float(best):.1f}" if best is not None else "-"
        hist = st.get("history", [])
        fails = [h.get("fail_reason") for h in hist if h.get("fail_reason")]
        if st.get("promoted"):
            status = "PROMOTED (kept best of %d)" % att; promoted += 1; settled += 1
        elif st.get("settled"):
            status = "OK"; settled += 1
        else:
            status = "PENDING"; pending += 1
        last = fails[-1] if fails else ""
        rows.append((num, status, att, best_s, len(fails), last))

    lines = []
    lines.append("NORFMARE VIDEO GATE - CLIP REPORT")
    lines.append("generated: " + time.strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("folder:    " + base)
    lines.append("")
    lines.append(f"{len(rows)} clips   |   {settled} done   |   {pending} pending"
                 f"   |   {promoted} kept-best-after-max-attempts")
    lines.append("")
    lines.append(f"{'CLIP':<6}{'STATUS':<30}{'TRIES':<7}{'BEST':<7}{'REJECTS':<9}LAST REJECT REASON")
    lines.append("-" * 110)
    for num, status, att, best_s, nfail, last in rows:
        lines.append(f"{num:<6}{status:<30}{att:<7}{best_s:<7}{nfail:<9}{last}")
    if promoted:
        lines.append("")
        lines.append("PROMOTED = never passed; the best of its attempts was kept so a file exists.")
        lines.append("Delete that clip's folder here to make it try again from scratch.")
    lines.append("")
    lines.append("Per-attempt detail: clip_NNN/report_aN.txt")
    lines.append("Judged frames:      clip_NNN/audit/*.jpg  (score is in the filename)")
    try:
        with open(os.path.join(base, "_REPORT.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    except Exception as e:
        print(f"[VideoGate] could not write _REPORT.txt: {e}")


def _requeue_self(api_prompt):
    """Add one more run of THIS workflow to the ComfyUI queue.

    A rejected clip therefore costs nothing from the batch the user queued:
    queue 21 runs for 21 clips and every rejection tops the queue back up.
    Bounded by max_attempts, because the gate settles a clip once its
    attempts are used up and then never requeues it again.
    """
    if not api_prompt:
        print("[VideoGate] auto-requeue: no prompt available, skipped")
        return False
    port = 8188
    try:
        import server
        port = int(getattr(server.PromptServer.instance, "port", 8188) or 8188)
    except Exception:
        pass
    try:
        body = json.dumps({"prompt": api_prompt}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/prompt", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
        print("[VideoGate] auto-requeue: added one more run for this clip")
        return True
    except Exception as e:
        print(f"[VideoGate] auto-requeue FAILED ({e}) -- queue one extra run manually")
        return False


# ======================================================================= node
class VideoGateNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "prompt": ("STRING", {"forceInput": True}),
                "clip_id": ("INT", {"forceInput": True}),
                # widget order below MUST stay in sync with saved workflows
                "model_id": ("STRING", {"default": "vikhyatk/moondream2"}),
                "device": (["cpu", "cuda", "auto"], {"default": "cpu"}),
                "precision": (["bf16", "fp16", "fp32"], {"default": "bf16"}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "seconds_to_check": ("FLOAT", {"default": 5.0, "min": 0.5,
                                               "max": 120.0, "step": 0.5}),
                "threshold": ("INT", {"default": 6, "min": 0, "max": 10}),
                "max_attempts": ("INT", {"default": 5, "min": 1, "max": 20}),
                "reject_criteria": ("STRING", {
                    "multiline": True,
                    "default": ("extra limbs, missing limbs, fused or extra fingers, "
                                "human hands on the horse puppet, garbled or melted face, "
                                "deformed or doubled eyes, open mouth on a non-narrator "
                                "character, visible text or watermark, duplicated character, "
                                "frozen frame, sudden glitch or colour explosion"),
                }),
                "rejects_dir": ("STRING", {"default": ""}),
                "block_on_fail": ("BOOLEAN", {"default": True}),
                # appended last on purpose: existing saved workflows keep
                # their widget alignment and just pick up the default.
                "frames_to_judge": ("INT", {"default": 6, "min": 2, "max": 16}),
                "head_seconds": ("FLOAT", {"default": 5.0, "min": 0.5,
                                           "max": 60.0, "step": 0.5}),
                # Appended last so existing saved workflows keep their widget
                # alignment. ON = a rejected clip adds its own retry run to the
                # queue, so N queued runs still yield N finished clips.
                "auto_requeue": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                # driven by ClipSelectorNorfmare.bypass_gate. TRUE = targeted
                # post-production regen: save the frames as-is, no judging, no
                # state, no requeue. Overwrite is handled downstream by the
                # saver's specific-numbers mode.
                "bypass": ("BOOLEAN", {"default": False, "forceInput": True}),
            },
            # named api_prompt, NOT prompt -- this node already has a
            # required input called prompt (the text one)
            "hidden": {"api_prompt": "PROMPT"},
        }

    RETURN_TYPES = ("IMAGE", "BOOLEAN", "STRING")
    RETURN_NAMES = ("frames", "passed", "judge_report")
    FUNCTION = "gate"
    CATEGORY = "Norfmare/Vision"

    # ------------------------------------------------------------- state io
    def _base_dir(self, rejects_dir):
        d = rejects_dir.strip()
        if not d:
            root = folder_paths.get_output_directory() if folder_paths else "output"
            d = os.path.join(root, "norfmare_video_gate")
        os.makedirs(d, exist_ok=True)
        return d

    def _clip_dir(self, base, clip_id):
        d = os.path.join(base, f"clip_{int(clip_id):03d}")
        os.makedirs(d, exist_ok=True)
        return d

    def _load_state(self, clip_dir):
        p = os.path.join(clip_dir, "state.json")
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"attempts": 0, "settled": False, "best_score": None,
                "best_attempt": None, "history": []}

    def _save_state(self, clip_dir, state):
        with open(os.path.join(clip_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def _store_best(self, clip_dir, frames):
        best = os.path.join(clip_dir, "best_frames")
        shutil.rmtree(best, ignore_errors=True)
        os.makedirs(best, exist_ok=True)
        for i in range(frames.shape[0]):
            arr = np.clip(frames[i].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(best, f"f_{i:05d}.png"))

    def _load_best(self, clip_dir):
        best = os.path.join(clip_dir, "best_frames")
        if not os.path.isdir(best):
            return None
        files = sorted(f for f in os.listdir(best) if f.endswith(".png"))
        if not files:
            return None
        stack = []
        for f in files:
            arr = np.asarray(Image.open(os.path.join(best, f)).convert("RGB"),
                             dtype=np.float32) / 255.0
            stack.append(torch.from_numpy(arr))
        return torch.stack(stack, dim=0)

    def _drop_best(self, clip_dir):
        shutil.rmtree(os.path.join(clip_dir, "best_frames"), ignore_errors=True)

    def _block(self, passed, report):
        if ExecutionBlocker is not None:
            return (ExecutionBlocker(None), passed, report)
        raise RuntimeError("[VideoGateNorfmare] save blocked:\n" + report)

    # ------------------------------------------------------------- judging
    def _heuristics(self, window):
        if window.shape[0] < 3:
            return None
        d = window[:, ::8, ::8, :].float()
        diffs = (d[1:] - d[:-1]).abs().mean(dim=(1, 2, 3))
        mean_d, max_d = float(diffs.mean()), float(diffs.max())
        if mean_d < FROZEN_MEAN_DIFF and max_d < FROZEN_MAX_DIFF:
            return f"frozen clip (mean frame diff {mean_d:.5f})"
        if max_d > GLITCH_MAX_DIFF:
            return f"glitch explosion (frame diff spike {max_d:.3f})"
        return None

    @staticmethod
    def _pick_indices(n, fps, frames_to_judge, head_seconds):
        """Choose which frames to judge.

        Two corrections over naive linspace:

        1. Frame 0 is skipped. In i2v the first frame IS the conditioning
           image, so it is clean by construction and can never fail --
           spending a sample on it is a wasted sample.

        2. Sampling is biased toward the head of the clip. LTX breakage
           concentrates in the opening seconds, and a flat linspace over a
           249-frame clip jumps straight from frame 0 to frame 82, leaving
           the first ~3.4s completely unchecked.
        """
        want = max(2, int(frames_to_judge))
        start = min(2, max(0, n - 1))                     # skip conditioning frame
        head_end = int(min(n - 1, max(start + 1, round(head_seconds * fps))))

        n_head = max(1, int(round(want * 0.6)))
        n_tail = max(1, want - n_head)

        head = np.linspace(start, head_end, num=min(n_head, max(1, head_end - start + 1)))
        if head_end < n - 1:
            # +1 sample then drop the first, so the tail does not open with a
            # frame sitting right next to the last head frame
            tail = np.linspace(head_end + 1, n - 1, num=n_tail + 1)[1:]
        else:
            tail = np.array([])

        idxs = np.unique(np.concatenate([head, tail]).astype(int))
        return [int(i) for i in idxs if 0 <= i < n]

    def _judge_frames(self, vlm, window, prompt, reject_criteria, audit_dir,
                      attempt, frames_to_judge, fps, head_seconds):
        n = window.shape[0]
        idxs = self._pick_indices(n, fps, frames_to_judge, head_seconds)
        head_end = int(min(n - 1, round(head_seconds * fps)))

        short_prompt = re.sub(r"\s+", " ", str(prompt)).strip()[:PROMPT_CLIP_CHARS]
        crit = str(reject_criteria).strip()

        scores, hits, lines = [], [], []
        for i in idxs:
            t0 = time.time()
            pil = _tensor_frame_to_pil(window[int(i)], JUDGE_MAX_SIDE)

            # encode once, ask twice -- the vision tower runs a single time
            enc = vlm.encode(pil)

            q_score = (
                "This is a frame from a practical hand-puppet animation. "
                f"Intended content: {short_prompt}. "
                "Rate the frame 0-10 for visual quality and correct anatomy "
                "(10 = clean, 0 = badly broken). Answer with only a number."
            )
            score = _parse_score(vlm.ask_enc(enc, pil, q_score))
            note = "" if score is not None else " (unparseable reply, neutral 5)"
            if score is None:
                score = 5.0
            scores.append(score)

            hit = False
            if crit:
                q_rej = ("Answer only yes or no. Does this frame clearly show any of "
                         f"the following problems: {crit}?")
                hit = _is_yes(vlm.ask_enc(enc, pil, q_rej))
            hits.append(hit)

            dt = time.time() - t0
            region = "head" if int(i) <= head_end else "tail"
            lines.append(f"  frame {int(i):4d} @{int(i)/max(fps,1):5.2f}s [{region}]: "
                         f"score {score:.1f}"
                         f"{' REJECT-HIT' if hit else ''}{note}  [{dt:.1f}s]")

            if audit_dir is not None:
                tag = (f"a{attempt}_f{int(i):04d}_t{int(i)/max(fps,1):05.2f}s"
                       f"_s{score:.0f}{'_HIT' if hit else ''}.jpg")
                _tensor_frame_to_pil(window[int(i)], AUDIT_MAX_SIDE).save(
                    os.path.join(audit_dir, tag), quality=88)

        return min(scores), any(hits), lines

    # ---------------------------------------------------------------- main
    def gate(self, frames, prompt, clip_id, model_id, device, precision,
             fps, seconds_to_check, threshold, max_attempts,
             reject_criteria, rejects_dir, block_on_fail,
             frames_to_judge=6, head_seconds=5.0, auto_requeue=True,
             bypass=False, api_prompt=None):

        base = self._base_dir(rejects_dir)
        clip_dir = self._clip_dir(base, clip_id)
        state = self._load_state(clip_dir)

        # Loud entry marker: if this line is absent from the console for a
        # given queue item, this node never executed for it -- whatever
        # dropped that clip happened somewhere else in the graph.
        print(f"[VideoGate] ENTER clip_id={clip_id} "
              f"frames={tuple(frames.shape)} state_dir={clip_dir}")

        # ---- targeted regen (bypass): save as-is, no judging/state/requeue --
        if bypass:
            report = (f"[VideoGate] clip {clip_id}: BYPASS (targeted regen) -- "
                      f"passing frames through to the saver, no judging.")
            print(report)
            return (frames, True, report)

        # ---- already settled: never save twice, never load the model -------
        if state.get("settled"):
            report = (f"[VideoGate] clip {clip_id}: already settled "
                      f"(attempt {state.get('best_attempt')}, "
                      f"score {state.get('best_score')}). Save blocked.\n"
                      f"Delete {clip_dir} to redo this clip.")
            print(report)
            return self._block(False, report)

        attempt = int(state["attempts"]) + 1
        window_n = max(2, min(frames.shape[0], int(round(fps * seconds_to_check))))
        window = frames[:window_n]

        audit_dir = os.path.join(clip_dir, "audit")
        os.makedirs(audit_dir, exist_ok=True)

        # ---- free pre-checks: can fail the clip without loading anything ---
        heur = self._heuristics(window)
        if heur is not None:
            min_score, frame_lines, fail_reason = 0.0, [f"  heuristic: {heur}"], heur
        else:
            # Model is loaded HERE -- after sampling and decode are done --
            # and released by the context manager before this node returns.
            with _TransientVLM(model_id, device, precision) as vlm:
                min_score, reject_hit, frame_lines = self._judge_frames(
                    vlm, window, prompt, reject_criteria, audit_dir, attempt,
                    frames_to_judge, fps, head_seconds)
            fail_reason = None
            if reject_hit:
                fail_reason = "reject-criteria hit"
            elif min_score < float(threshold):
                fail_reason = f"min frame score {min_score:.1f} < threshold {threshold}"

        passed = fail_reason is None

        report = "\n".join(
            [f"[VideoGate] clip {clip_id} attempt {attempt}/{max_attempts}: "
             + ("PASS" if passed else f"FAIL ({fail_reason})"),
             f"  window: first {window_n} frames ({window_n / max(fps, 1):.1f}s), "
             f"min score {min_score:.1f}, threshold {threshold}"]
            + frame_lines)

        state["attempts"] = attempt
        state["history"].append({"attempt": attempt, "min_score": min_score,
                                 "passed": passed, "fail_reason": fail_reason})
        with open(os.path.join(clip_dir, f"report_a{attempt}.txt"),
                  "w", encoding="utf-8") as f:
            f.write(report)

        # ---- pass ----------------------------------------------------------
        if passed:
            state.update({"settled": True, "best_score": min_score,
                          "best_attempt": attempt})
            self._drop_best(clip_dir)
            self._save_state(clip_dir, state)
            _write_summary(base)
            print(report)
            return (frames, True, report)

        # ---- fail: keep best-so-far ----------------------------------------
        if state["best_score"] is None or min_score > float(state["best_score"]):
            self._store_best(clip_dir, frames)
            state["best_score"], state["best_attempt"] = min_score, attempt
            report += f"\n  archived as best-so-far ({min_score:.1f})"

        # ---- out of attempts: promote the best candidate --------------------
        if attempt >= int(max_attempts):
            state["settled"] = True
            state["promoted"] = True
            self._save_state(clip_dir, state)
            best = self._load_best(clip_dir)
            if best is None:
                best = frames
            self._drop_best(clip_dir)
            _write_summary(base)
            report += (f"\n  attempts exhausted -> promoting best candidate "
                       f"(attempt {state['best_attempt']}, "
                       f"score {state['best_score']:.1f}) to the saver")
            print(report)
            return (best, False, report)

        # ---- fail with attempts left: block the save ------------------------
        self._save_state(clip_dir, state)
        _write_summary(base)
        if auto_requeue:
            if _requeue_self(api_prompt):
                report += "\n  retry run added to the queue automatically"
            else:
                report += "\n  could not auto-requeue -- add one run manually"
        else:
            report += "\n  save blocked -- re-queue the workflow to spend the next attempt"
        print(report)
        if block_on_fail:
            return self._block(False, report)
        return (frames, False, report)


NODE_CLASS_MAPPINGS = {"VideoGateNorfmare": VideoGateNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"VideoGateNorfmare": "Video Gate Norfmare"}
