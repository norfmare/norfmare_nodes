"""
relay_length_norfmare.py — drop into norfmare_nodes/.

Takes a prompt (relay-format or plain) plus a target duration in seconds and
works out the clip length for you:

  * snaps the frame count to something LTX will actually accept
    ((frames - 1) divisible by 8 by default)
  * rescales the per-beat frame numbers so they sum to exactly that count
  * hands back the rewritten prompt AND the number to feed the latent

Three nodes:

  RelayPromptCyclerNorfmare  reads a relay-format file, one scenario per index,
                             reads that scenario's own duration if it has one,
                             outputs the corrected prompt + total_frames
  ClipLengthNorfmare         seconds + fps -> a valid frame count. Standalone,
                             for when you just need the number.
  RelayRescaleNorfmare       same rescale applied to a prompt string arriving
                             from anywhere else

Per-scenario duration goes in the prompt line as [14s] or @14s, right after the
number:

  3. [5s] GLOBAL: image 1 is pig_socialite, image 2 is boulevard_wide; ...
       80: the pig turns slowly toward camera
       41: he settles, chin lifted

The tag is stripped before the prompt reaches the sampler. No tag means the
node's own `seconds` widget is used.

Plain single-beat prompt files (no `frames:` lines) work too — they just come
back unchanged with the right frame count alongside.
"""

import math
import os
import re

SCENARIO_RE = re.compile(r"^\s*(\d+)\s*[.)]\s+(.*)$")
BEAT_RE = re.compile(r"^\s*(\d+)\s*:\s*(.+?)\s*$")
# `dork_boy: line` — a speaker line in a dialogue script, not prompt text
SPEAKER_LINE_RE = re.compile(r"^\s*[A-Za-z][A-Za-z0-9 _\-]{0,40}\s*:\s*\S")
DUR_BRACKET_RE = re.compile(
    r"[\[\(]\s*(\d+(?:[.,]\d+)?)\s*(?:s|sec|secs|seconds)\s*[\]\)]\s*", re.I)
DUR_AT_RE = re.compile(
    r"@\s*(\d+(?:[.,]\d+)?)\s*(?:s|sec|secs|seconds)?\s*", re.I)


# ------------------------------------------------------------------- helpers

def parse_duration(text):
    """Pull a [14s] / @14s tag off the front of a prompt. Returns (secs, rest)."""
    for pattern in (DUR_BRACKET_RE, DUR_AT_RE):
        match = pattern.search(text or "")
        if match:
            value = float(match.group(1).replace(",", "."))
            stripped = (text[:match.start()] + text[match.end():]).strip()
            return value, stripped
    return None, (text or "").strip()


TS_RE = re.compile(r"^(?:(\d+):)?(\d+(?:[.,]\d+)?)$")
DUR_RANGE_RE = re.compile(
    r"[\[\(]\s*((?:\d+:)?\d+(?:[.,]\d+)?)\s*[-\u2013\u2014]\s*"
    r"((?:\d+:)?\d+(?:[.,]\d+)?)\s*(?:s|sec|secs|seconds)?\s*[\]\)]\s*", re.I)


def parse_timestamp(text):
    """'1:23' -> 83.0, '14' -> 14.0, '9.5' -> 9.5."""
    match = TS_RE.match((text or "").strip().replace(",", "."))
    if not match:
        return None
    minutes = float(match.group(1) or 0)
    return minutes * 60.0 + float(match.group(2))


def parse_cue(text):
    """Pull a [0:00-0:14] range or a [14s] duration off the front of a prompt.

    Returns (start, end, seconds, stripped_text). start/end are absolute
    seconds and are None for a bare duration tag.
    """
    match = DUR_RANGE_RE.search(text or "")
    if match:
        start = parse_timestamp(match.group(1))
        end = parse_timestamp(match.group(2))
        stripped = (text[:match.start()] + text[match.end():]).strip()
        if start is not None and end is not None and end > start:
            return start, end, end - start, stripped
        return None, None, None, stripped

    seconds, stripped = parse_duration(text)
    return None, None, seconds, stripped


def clip_plan(scenarios, default_seconds, fps, modulus=8, base=1,
              mode="nearest"):
    """Lay every scenario on one timeline.

    Absolute [start-end] cues self-correct: each clip's length is measured
    from where the previous clip actually ended to this clip's target end, so
    the ~1-frame rounding error per clip never accumulates.

    Returns a list of dicts: number, frames, start, duration, target_end.
    """
    plan = []
    position = 0.0
    for scenario in scenarios:
        target_end = scenario.get("cue_end")
        if target_end is not None and target_end > position:
            wanted = target_end - position
        else:
            wanted = scenario.get("seconds") or default_seconds

        frames = snap_frames(wanted, fps, modulus, base, mode)
        duration = frames / float(fps)
        plan.append({"number": scenario.get("number"),
                     "frames": frames,
                     "start": position,
                     "duration": duration,
                     "target_end": target_end})
        position += duration
    return plan


def snap_frames(seconds, fps, modulus=8, base=1, mode="nearest", minimum=None):
    """Nearest frame count satisfying (n - base) % modulus == 0."""
    minimum = minimum if minimum is not None else base + modulus
    raw = seconds * fps
    steps = (raw - base) / modulus

    if mode == "up":
        candidates = [math.ceil(steps)]
    elif mode == "down":
        candidates = [math.floor(steps)]
    else:
        candidates = [math.floor(steps), math.ceil(steps)]

    best = None
    for step in candidates:
        value = int(base + step * modulus)
        if value < minimum:
            value = int(minimum)
        if best is None or abs(value - raw) < abs(best - raw):
            best = value
    return int(best)


def rescale_beats(beats, total, min_beat=48):
    """Scale (frames, text) beats so they sum to exactly `total`."""
    if not beats:
        return []

    items = [(max(int(f), 1), t) for f, t in beats]

    # too many beats to give each one a sane minimum? merge the smallest away.
    while len(items) > 1 and len(items) * min_beat > total:
        index = min(range(len(items)), key=lambda k: items[k][0])
        other = index - 1 if index > 0 else 1
        low, high = sorted((index, other))
        merged = (items[low][0] + items[high][0],
                  f"{items[low][1]} {items[high][1]}")
        items = items[:low] + [merged] + items[high + 1:]

    weights = [f for f, _ in items]
    scale = total / float(sum(weights))
    out = [max(min_beat, int(round(f * scale))) for f in weights]

    # force an exact sum by pushing the drift onto the longest beat
    longest = out.index(max(out))
    out[longest] += total - sum(out)
    if out[longest] < 1:
        return [(total, " ".join(t for _, t in items))]

    return [(out[i], items[i][1]) for i in range(len(items))]


def parse_relay_file(path):
    """Return a list of dicts: number, seconds, global_text, beats."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Prompt file not found: {path}")

    scenarios = []
    current = None

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue

            scenario_match = SCENARIO_RE.match(line)
            beat_match = BEAT_RE.match(line)

            if scenario_match and not beat_match:
                if current:
                    scenarios.append(current)
                cue_start, cue_end, seconds, body = parse_cue(
                    scenario_match.group(2))
                current = {"number": int(scenario_match.group(1)),
                           "seconds": seconds,
                           "cue_start": cue_start,
                           "cue_end": cue_end,
                           "global_text": body,
                           "beats": []}
            elif beat_match and current is not None:
                current["beats"].append(
                    (int(beat_match.group(1)), beat_match.group(2)))
            elif SPEAKER_LINE_RE.match(line):
                continue          # dialogue belongs to the script node
            elif current is not None:
                current["global_text"] += " " + line.strip()
            else:
                cue_start, cue_end, seconds, body = parse_cue(line.strip())
                current = {"number": len(scenarios) + 1, "seconds": seconds,
                           "cue_start": cue_start, "cue_end": cue_end,
                           "global_text": body, "beats": []}

    if current:
        scenarios.append(current)
    if not scenarios:
        raise ValueError(f"No prompts found in {path}")
    return scenarios


def parse_relay_text(text):
    """Same as parse_relay_file but for a string holding ONE scenario."""
    lines = [l for l in (text or "").splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if not lines:
        return {"number": 0, "seconds": None, "cue_start": None,
                "cue_end": None, "global_text": "", "beats": []}

    head = lines[0]
    match = SCENARIO_RE.match(head)
    body = match.group(2) if (match and not BEAT_RE.match(head)) else head
    number = int(match.group(1)) if (match and not BEAT_RE.match(head)) else 0
    cue_start, cue_end, seconds, body = parse_cue(body)

    beats = []
    for line in lines[1:]:
        beat_match = BEAT_RE.match(line)
        if beat_match:
            beats.append((int(beat_match.group(1)), beat_match.group(2)))
        else:
            body += " " + line.strip()

    return {"number": number, "seconds": seconds, "cue_start": cue_start,
            "cue_end": cue_end, "global_text": body.strip(), "beats": beats}


def format_scenario(number, global_text, beats, number_style="source"):
    """number_style: 'source' keeps the file's number, 'always_1' forces 1.,
    'none' drops the number entirely."""
    if number_style == "none":
        head = global_text
    elif number_style == "always_1":
        head = f"1. {global_text}"
    else:
        head = f"{number}. {global_text}" if number else global_text
    if not beats:
        return head
    lines = [head] + [f"   {frames}: {text}" for frames, text in beats]
    return "\n".join(lines)


def beats_block(beats):
    return "\n".join(f"{frames}: {text}" for frames, text in beats)


# ---------------------------------------------------------------------- nodes

class ClipLengthNorfmare:
    """Seconds in, a frame count the sampler will accept out."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("FLOAT", {"default": 10.0, "min": 0.1,
                                      "max": 600.0, "step": 0.1}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "round_mode": (["nearest", "up", "down"],),
            },
            "optional": {
                "modulus": ("INT", {"default": 8, "min": 1, "max": 64}),
                "base": ("INT", {"default": 1, "min": 0, "max": 64}),
            },
        }

    RETURN_TYPES = ("INT", "FLOAT", "STRING")
    RETURN_NAMES = ("total_frames", "actual_seconds", "report")
    FUNCTION = "run"
    CATEGORY = "Norfmare/video"

    def run(self, seconds, fps, round_mode, modulus=8, base=1):
        frames = snap_frames(seconds, fps, modulus, base, round_mode)
        actual = frames / float(fps)
        report = (f"{seconds:.2f}s requested -> {frames} frames "
                  f"= {actual:.2f}s at {fps}fps")
        return (frames, actual, report)


class RelayPromptCyclerNorfmare:
    """Reads a relay-format prompt file and sizes each clip correctly."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "", "multiline": False}),
                "index": ("INT", {"default": 1, "min": 1, "max": 100000,
                                  "control_after_generate": True}),
                "wrap": ("BOOLEAN", {"default": True}),
                "seconds": ("FLOAT", {"default": 10.0, "min": 0.1,
                                      "max": 600.0, "step": 0.1}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "use_file_duration": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "round_mode": (["nearest", "up", "down"],),
                "min_beat_frames": ("INT", {"default": 48, "min": 1,
                                            "max": 2000}),
                "modulus": ("INT", {"default": 8, "min": 1, "max": 64}),
                "base": ("INT", {"default": 1, "min": 0, "max": 64}),
                "number_style": (["always_1", "source", "none"],),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT", "INT", "FLOAT",
                    "INT", "INT")
    RETURN_NAMES = ("prompt", "global_only", "beats", "total_frames", "fps",
                    "actual_seconds", "number", "total")
    FUNCTION = "run"
    CATEGORY = "Norfmare/video"

    @classmethod
    def IS_CHANGED(cls, file_path, index, **kwargs):
        try:
            return f"{os.path.getmtime(file_path)}-{index}-{kwargs}"
        except OSError:
            return f"missing-{index}"

    def run(self, file_path, index, wrap, seconds, fps, use_file_duration,
            round_mode="nearest", min_beat_frames=48, modulus=8, base=1,
            number_style="always_1"):
        scenarios = parse_relay_file(file_path)

        position = index - 1
        if position >= len(scenarios):
            if not wrap:
                raise IndexError(
                    f"index {index} past end ({len(scenarios)} prompts)")
            position %= len(scenarios)

        scenario = scenarios[position]

        if use_file_duration:
            plan = clip_plan(scenarios, seconds, fps, modulus, base, round_mode)
            total_frames = plan[position]["frames"]
        else:
            total_frames = snap_frames(seconds, fps, modulus, base, round_mode)
        beats = rescale_beats(scenario["beats"], total_frames, min_beat_frames)

        prompt = format_scenario(scenario["number"], scenario["global_text"],
                                 beats, number_style)

        return (prompt, scenario["global_text"], beats_block(beats),
                total_frames, fps, total_frames / float(fps),
                scenario["number"], len(scenarios))


class RelayRescaleNorfmare:
    """Resize the beats of a prompt string that came from somewhere else."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"forceInput": True}),
                "seconds": ("FLOAT", {"default": 10.0, "min": 0.1,
                                      "max": 600.0, "step": 0.1}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "use_prompt_duration": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "round_mode": (["nearest", "up", "down"],),
                "min_beat_frames": ("INT", {"default": 48, "min": 1,
                                            "max": 2000}),
                "modulus": ("INT", {"default": 8, "min": 1, "max": 64}),
                "base": ("INT", {"default": 1, "min": 0, "max": 64}),
                "number_style": (["always_1", "source", "none"],),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT", "FLOAT")
    RETURN_NAMES = ("prompt", "global_only", "beats", "total_frames",
                    "actual_seconds")
    FUNCTION = "run"
    CATEGORY = "Norfmare/video"

    def run(self, prompt, seconds, fps, use_prompt_duration,
            round_mode="nearest", min_beat_frames=48, modulus=8, base=1,
            number_style="always_1"):
        scenario = parse_relay_text(prompt)

        target = seconds
        if use_prompt_duration and scenario["seconds"]:
            target = scenario["seconds"]

        total_frames = snap_frames(target, fps, modulus, base, round_mode)
        beats = rescale_beats(scenario["beats"], total_frames, min_beat_frames)

        text = format_scenario(scenario["number"], scenario["global_text"],
                               beats, number_style)

        return (text, scenario["global_text"], beats_block(beats),
                total_frames, total_frames / float(fps))


NODE_CLASS_MAPPINGS = {
    "ClipLengthNorfmare": ClipLengthNorfmare,
    "RelayPromptCyclerNorfmare": RelayPromptCyclerNorfmare,
    "RelayRescaleNorfmare": RelayRescaleNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ClipLengthNorfmare": "Clip Length (Norfmare)",
    "RelayPromptCyclerNorfmare": "Relay Prompt Cycler (Norfmare)",
    "RelayRescaleNorfmare": "Relay Rescale (Norfmare)",
}
