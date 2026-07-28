"""
script_dialogue_norfmare.py — drop into norfmare_nodes/ alongside
relay_length_norfmare.py (it imports the cue/timeline helpers from it).

The bridge between a written script and the two halves of a clip: the visual
prompt that goes to the router and the sampler, and the spoken line that goes
to the voice router and the TTS clone.

Script format — the prompt file you already write, with dialogue added:

  1. [8s] image 1 is dork_boy, image 2 is graveyard; wide shot of the moonlit
     graveyard, the boy standing small among leaning headstones
       dork_boy: I really don't think we should be here.

  2. [10s] image 1 is wizard, image 2 is graveyard; the hovering wizard turns
     slowly toward camera
       wizard: Nonsense. Nothing has ever gone wrong in this graveyard.

  3. [6s] image 1 is graveyard; the empty graveyard, fog settling between the
     stones, no characters present

A line is DIALOGUE when the word before the colon is a name: `dork_boy: ...`.
A line is a RELAY BEAT when it is a number: `120: he turns to camera`. Both can
appear in the same entry, so one file drives Cycler mode, Relay mode, and the
voice router.

Entry 3 has no dialogue — a silent clip, sized from its [6s] tag.

ONE SPEAKER PER ENTRY. This is not a parser limitation, it is what LTX can
actually lip-sync: two characters talking inside one generation is where mouths
start moving on the wrong puppet. Cut between them instead — an entry per line,
shot/reverse-shot. `on_multi_speaker` decides whether a second speaker in one
entry is an error (default, catches it in the script) or a warning.
"""

import os
import re

try:
    from .relay_length_norfmare import (
        BEAT_RE, SCENARIO_RE, beats_block, clip_plan, format_scenario,
        parse_cue, rescale_beats, snap_frames,
    )
except ImportError:  # loaded as a flat module
    from relay_length_norfmare import (
        BEAT_RE, SCENARIO_RE, beats_block, clip_plan, format_scenario,
        parse_cue, rescale_beats, snap_frames,
    )

# a name before the colon, not a number — `dork_boy: line` / `the wizard: line`
SPEAKER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _\-]{0,40})\s*:\s*(.+?)\s*$")


def parse_script_file(path):
    """Return a list of entries: number, cue/seconds, prompt, beats, lines."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Script file not found: {path}")

    entries = []
    current = None

    def start(number, text):
        cue_start, cue_end, seconds, body = parse_cue(text)
        return {"number": number, "seconds": seconds, "cue_start": cue_start,
                "cue_end": cue_end, "global_text": body, "beats": [],
                "lines": []}

    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue

            scenario = SCENARIO_RE.match(raw)
            beat = BEAT_RE.match(raw)
            speaker = SPEAKER_RE.match(raw)

            if scenario and not beat and not speaker:
                if current:
                    entries.append(current)
                current = start(int(scenario.group(1)), scenario.group(2))
            elif beat and current is not None:
                current["beats"].append((int(beat.group(1)), beat.group(2)))
            elif speaker and current is not None:
                tag = speaker.group(1).strip().replace(" ", "_").lower()
                current["lines"].append((tag, speaker.group(2).strip()))
            elif current is not None:
                current["global_text"] += " " + raw.strip()
            else:
                current = start(len(entries) + 1, raw.strip())

    if current:
        entries.append(current)
    if not entries:
        raise ValueError(f"No entries found in {path}")
    return entries


def _speakers(lines):
    seen = []
    for tag, _ in lines:
        if tag not in seen:
            seen.append(tag)
    return seen


class ScriptDialogueCyclerNorfmare:
    """One script entry per run: the picture half and the spoken half."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "script_path": ("STRING", {"default": "", "multiline": False}),
                "index": ("INT", {"default": 1, "min": 1, "max": 100000,
                                  "control_after_generate": True}),
                "wrap": ("BOOLEAN", {"default": True}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "default_seconds": ("FLOAT", {"default": 10.0, "min": 0.1,
                                              "max": 600.0, "step": 0.1}),
            },
            "optional": {
                "on_multi_speaker": (["error", "warn and use first"],),
                "number_style": (["always_1", "source", "none"],),
                "round_mode": (["nearest", "up", "down"],),
                "min_beat_frames": ("INT", {"default": 48, "min": 1,
                                            "max": 2000}),
                "modulus": ("INT", {"default": 8, "min": 1, "max": 64}),
                "base": ("INT", {"default": 1, "min": 0, "max": 64}),
                "line_separator": ("STRING", {"default": " "}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "BOOLEAN",
                    "INT", "FLOAT", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "dialogue", "dialogue_tagged", "speaker",
                    "has_dialogue", "min_frames", "min_seconds", "number",
                    "total", "report")
    FUNCTION = "run"
    CATEGORY = "Norfmare/video"

    @classmethod
    def IS_CHANGED(cls, script_path, index, **kwargs):
        try:
            return f"{os.path.getmtime(script_path)}-{index}"
        except OSError:
            return f"missing-{index}"

    def run(self, script_path, index, wrap, fps, default_seconds,
            on_multi_speaker="error", number_style="always_1",
            round_mode="nearest", min_beat_frames=48, modulus=8, base=1,
            line_separator=" "):

        entries = parse_script_file(script_path)

        position = index - 1
        if position >= len(entries):
            if not wrap:
                raise IndexError(
                    f"index {index} past end ({len(entries)} entries)")
            position %= len(entries)

        entry = entries[position]
        lines = entry["lines"]
        speakers = _speakers(lines)

        if len(speakers) > 1:
            message = (
                f"Entry {entry['number']} has {len(speakers)} speakers "
                f"({', '.join(speakers)}). LTX lip-syncs one mouth per "
                f"generation — split this into one entry per speaker.")
            if on_multi_speaker == "error":
                raise ValueError(message)
            print(f"[ScriptDialogueCyclerNorfmare] WARNING: {message}")
            speakers = speakers[:1]
            lines = [(t, s) for t, s in lines if t == speakers[0]]

        speaker = speakers[0] if speakers else ""
        spoken = line_separator.join(text for _, text in lines).strip()
        tagged = "\n".join(f"{tag}: {text}" for tag, text in lines)

        # the stated duration is a FLOOR when there is dialogue, and the exact
        # length when the clip is silent — TTS decides the rest downstream
        plan = clip_plan(entries, default_seconds, fps, modulus, base,
                         round_mode)
        min_frames = plan[position]["frames"]

        beats = rescale_beats(entry["beats"], min_frames, min_beat_frames)
        prompt = format_scenario(entry["number"], entry["global_text"], beats,
                                 number_style)

        report = (f"entry {entry['number']}/{len(entries)}: "
                  f"{'silent' if not spoken else f'{speaker} speaks'}, "
                  f"floor {min_frames} frames "
                  f"({min_frames / float(fps):.2f}s)")
        if spoken:
            words = len(spoken.split())
            report += f", {words} words (~{words / 2.5:.1f}s of speech)"
        print(f"[ScriptDialogueCyclerNorfmare] {report}")

        return (prompt, spoken, tagged, speaker, bool(spoken), min_frames,
                min_frames / float(fps), entry["number"], len(entries), report)


class ScriptPlanNorfmare:
    """Read the whole script and report it before rendering anything.

    Flags the two mistakes that cost a render: an entry with more than one
    speaker, and a stated duration that cannot hold the dialogue it contains
    (rough estimate at ~2.5 words per second).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "script_path": ("STRING", {"default": ""}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "default_seconds": ("FLOAT", {"default": 10.0, "min": 0.1,
                                              "max": 600.0, "step": 0.1}),
            },
            "optional": {
                "words_per_second": ("FLOAT", {"default": 2.5, "min": 0.5,
                                               "max": 10.0, "step": 0.1}),
                "round_mode": (["nearest", "up", "down"],),
                "modulus": ("INT", {"default": 8, "min": 1, "max": 64}),
                "base": ("INT", {"default": 1, "min": 0, "max": 64}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "FLOAT", "INT")
    RETURN_NAMES = ("report", "entry_count", "total_seconds", "problem_count")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Norfmare/video"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, script_path, fps, default_seconds, words_per_second=2.5,
            round_mode="nearest", modulus=8, base=1):
        entries = parse_script_file(script_path)
        plan = clip_plan(entries, default_seconds, fps, modulus, base,
                         round_mode)

        lines = [f"{len(entries)} entries at {fps}fps",
                 "   n | frames |  floor | speaker      | words | est.  | fits"]
        problems = []
        cast = {}

        for entry, slot in zip(entries, plan):
            speakers = _speakers(entry["lines"])
            spoken = " ".join(t for _, t in entry["lines"])
            words = len(spoken.split())
            estimate = words / words_per_second if words else 0.0
            floor = slot["frames"] / float(fps)
            who = speakers[0] if speakers else "-"

            for tag in speakers:
                cast[tag] = cast.get(tag, 0) + 1

            if len(speakers) > 1:
                fits = "MULTI"
                problems.append(
                    f"entry {entry['number']}: {len(speakers)} speakers "
                    f"({', '.join(speakers)}) — split it")
            elif estimate > floor + 0.05:
                fits = "over"
                problems.append(
                    f"entry {entry['number']}: ~{estimate:.1f}s of dialogue in "
                    f"a {floor:.1f}s clip — the clip will stretch to fit")
            else:
                fits = "ok"

            lines.append(
                f"  {str(entry['number']).rjust(2)} | "
                f"{str(slot['frames']).rjust(6)} | {floor:6.2f} | "
                f"{who[:12].ljust(12)} | {str(words).rjust(5)} | "
                f"{estimate:5.1f} | {fits}")

        total = sum(slot["duration"] for slot in plan)
        lines.append(f"  floor total {total:.2f}s "
                     f"({total / 60.0:.1f} min before TTS stretches anything)")

        if cast:
            lines.append("  voices needed: "
                         + ", ".join(f"voice_{tag} ({n})"
                                     for tag, n in sorted(cast.items())))
        if problems:
            lines.append(f"  {len(problems)} thing(s) to look at:")
            lines += [f"    - {p}" for p in problems]
        else:
            lines.append("  no problems found")

        report = "\n".join(lines)
        print("[ScriptPlanNorfmare]\n" + report)
        return (report, len(entries), total, len(problems))


NODE_CLASS_MAPPINGS = {
    "ScriptDialogueCyclerNorfmare": ScriptDialogueCyclerNorfmare,
    "ScriptPlanNorfmare": ScriptPlanNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ScriptDialogueCyclerNorfmare": "Script Dialogue Cycler (Norfmare)",
    "ScriptPlanNorfmare": "Script Plan (Norfmare)",
}
