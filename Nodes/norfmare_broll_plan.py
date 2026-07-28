"""
Norfmare B-roll Plan
====================

Reads a timecoded transcript and asks your local llama-server which moments
deserve a b-roll cutaway. Emits a plain-text plan (no JSON in sight) that doubles
as your generate-list and your place-list:

    broll_000 | 5.00 - 8.00
    close up of a computer fan spinning, blue LED glow, marstylehqcbow

    broll_001 | 14.00 - 17.00
    hands typing fast on a mechanical keyboard, overhead, marstylehqcbow

The header line names the file you save. Clips are numbered in order, sorted by
time, so the number is the whole linkage: generate broll_000 from its prompt,
save broll_000.mp4 in your b-roll folder, and Place drops it on that span.

- stdlib only (urllib), nothing for requirements.txt.
- talks to llama.cpp's OpenAI-compatible /v1/chat/completions.
- the style block is yours: paste the Mares anchors for series b-roll, or
  "marstylehqcbow" for AI-workflow cutaways. It is appended verbatim to every
  prompt in code (never paraphrased by the model).

Wire `broll_plan` straight into Place, or through an EditableMarkup node first to
tweak timings/prompts. Drop this file in your Nodes/ folder.
"""

import json
import re
import urllib.request


DEFAULT_SYSTEM_PROMPT = (
    "You are a b-roll editor for a YouTube video. You are given a transcript with "
    "timecodes in seconds. Choose the moments where cutting away to a short b-roll "
    "clip strengthens the narration.\n\n"
    "The clips are generated later and saved in order as broll_000, broll_001, "
    "broll_002, ... So the ORDER you return them in is their clip number: you MUST "
    "sort them by start time, earliest first.\n\n"
    "Return ONLY a JSON array. Each element is an object with exactly these keys:\n"
    '  "start": number (seconds the b-roll begins)\n'
    '  "end":   number (seconds it ends)\n'
    '  "prompt": string (a vivid description of what is ON SCREEN in the clip)\n\n'
    "Rules:\n"
    "- At most {max_clips} clips, sorted by start time.\n"
    "- Each clip between {min_clip} and {max_clip} seconds long.\n"
    "- Leave at least {min_gap} seconds between clips. Do NOT cover the whole video; "
    "the talking-head base should still carry most of the runtime.\n"
    "- Prefer concrete, illustrable ideas (an object, an action, a place, a process). "
    "Skip abstract filler.\n"
    "- The prompt describes only the visible scene for a text-to-video model: one "
    "continuous shot, present tense. No narration, no captions, no on-screen text.\n"
    "- Output the raw JSON array and nothing else. No markdown, no code fences, no prose."
)

PLAN_HEADER = (
    "# B-roll plan. Generate each prompt below and save the clip in your b-roll\n"
    "# folder using the name shown (e.g. broll_000.mp4). Keep each\n"
    "# 'broll_NNN | start - end' header line; edit timings or prompts freely."
)


def _post_chat(url, payload, timeout):
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=data,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _extract_json_array(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model did not return a JSON array. Got:\n" + text[:800])
    return json.loads(text[start:end + 1])


def _transcript_duration(transcript):
    times = [float(x) for x in re.findall(r"\d+\.\d+", transcript)]
    return max(times) if times else None


class NorfmareBrollPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript": ("STRING", {"multiline": True, "default": ""}),
                "llama_url": ("STRING", {"default": "http://127.0.0.1:8001"}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "style_guide": ("STRING", {"multiline": True, "default": "marstylehqcbow"}),
                "max_clips": ("INT", {"default": 8, "min": 1, "max": 100}),
                "min_gap_seconds": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 120.0, "step": 0.5}),
                "min_clip_seconds": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 30.0, "step": 0.5}),
                "max_clip_seconds": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 60.0, "step": 0.5}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 4096, "min": 256, "max": 32768}),
                "timeout_seconds": ("INT", {"default": 600, "min": 10, "max": 3600}),
                "system_prompt": ("STRING", {"multiline": True, "default": DEFAULT_SYSTEM_PROMPT}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("broll_plan", "count")
    FUNCTION = "plan"
    CATEGORY = "Norfmare/Broll"

    def plan(self, transcript, llama_url, model="", style_guide="marstylehqcbow",
             max_clips=8, min_gap_seconds=4.0, min_clip_seconds=3.0,
             max_clip_seconds=5.0, temperature=0.7, max_tokens=4096,
             timeout_seconds=600, system_prompt=DEFAULT_SYSTEM_PROMPT):

        transcript = (transcript or "").strip()
        if not transcript:
            raise ValueError("NorfmareBrollPlan: transcript is empty.")

        if max_clip_seconds < min_clip_seconds:
            max_clip_seconds = min_clip_seconds

        total = _transcript_duration(transcript)

        sys = system_prompt.format(
            max_clips=max_clips,
            min_clip=min_clip_seconds,
            max_clip=max_clip_seconds,
            min_gap=min_gap_seconds,
        )

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": transcript},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }

        try:
            resp = _post_chat(llama_url, payload, timeout_seconds)
        except Exception as e:
            raise RuntimeError(f"NorfmareBrollPlan: request to {llama_url} failed: {e}")

        try:
            content = resp["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(
                "NorfmareBrollPlan: unexpected server response:\n" + json.dumps(resp)[:800]
            )

        raw_items = _extract_json_array(content)
        if not isinstance(raw_items, list):
            raise ValueError("NorfmareBrollPlan: expected a JSON array, got something else.")

        # normalise -> sort -> clamp -> enforce gap -> cap
        prelim = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            try:
                s = float(item["start"])
                e = float(item["end"])
                p = str(item["prompt"]).strip()
            except (KeyError, ValueError, TypeError):
                continue
            if p:
                prelim.append((s, e, p))
        prelim.sort(key=lambda x: x[0])

        style = (style_guide or "").strip()
        cleaned = []
        prev_end = -1e9
        for s, e, p in prelim:
            s = max(0.0, s)
            if total is not None:
                s = min(s, max(0.0, total - min_clip_seconds))
            dur = e - s
            if dur < min_clip_seconds:
                e = s + min_clip_seconds
            elif dur > max_clip_seconds:
                e = s + max_clip_seconds
            if total is not None:
                e = min(e, total)
            if s < prev_end + min_gap_seconds:
                continue
            prompt = (p + " " + style).strip() if style else p
            cleaned.append({"index": len(cleaned), "start": round(s, 2),
                            "end": round(e, 2), "prompt": prompt})
            prev_end = e
            if len(cleaned) >= max_clips:
                break

        # render the plan as plain markup (this is the only thing the user sees)
        if cleaned:
            blocks = [
                f"broll_{it['index']:03d} | {it['start']:.2f} - {it['end']:.2f}\n{it['prompt']}"
                for it in cleaned
            ]
            markup = PLAN_HEADER + "\n\n" + "\n\n".join(blocks)
        else:
            markup = PLAN_HEADER + "\n\n# (no b-roll spans planned)"

        return (markup, len(cleaned))


NODE_CLASS_MAPPINGS = {"NorfmareBrollPlan": NorfmareBrollPlan}
NODE_DISPLAY_NAME_MAPPINGS = {"NorfmareBrollPlan": "Norfmare B-roll Plan"}
