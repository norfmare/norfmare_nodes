"""
Silence From Words (Norfmare)
-----------------------------
Auto-removes long pauses from a transcript-driven audio edit.

Drop this between **Import Markup** and **Surgical Slicer**. It reads the word
timings (`word_data`) and the `edit_plan`, and wherever two KEPT, consecutive
words are separated by a pause longer than `threshold_s`, it splits the run by
inserting a tiny gap entry. The Surgical Slicer then drops the real pause and
leaves `keep_ms` of clean silence in its place.

Why a gap entry: the Slicer builds each kept "span" from the first word's start
to the last word's end, so a pause sitting between two consecutive kept words is
swallowed inside one span and preserved. A gap entry is the only thing that
forces a span break there — which is exactly what drops the pause.

Inputs
  word_data : LIST of {"text", "start", "end"}            (Timecoded Transcribe)
  edit_plan : LIST of {"type":"word","index":i}
                   or {"type":"gap","seconds":s}           (Import Markup)
Outputs
  edit_plan : LIST  -> wire into Surgical Slicer's `edit_plan`
  cuts      : INT   -> how many pauses were removed (handy on a Show Text)
"""


class SilenceFromWordsNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "word_data": ("LIST",),
                "edit_plan": ("LIST",),
                "threshold_s": ("FLOAT", {
                    "default": 0.6, "min": 0.1, "max": 10.0, "step": 0.05,
                    "tooltip": "Pauses LONGER than this (between two kept, consecutive words) get cut. "
                               "0.5-0.8s tightens talking-head pacing without clipping natural beats."}),
                "keep_ms": ("INT", {
                    "default": 120, "min": 10, "max": 2000, "step": 10,
                    "tooltip": "Silence left where a pause was removed. ~100-150ms reads natural; "
                               "lower = tighter/jumpier. (Below ~10ms can confuse the crossfade.)"}),
            }
        }

    RETURN_TYPES = ("LIST", "INT")
    RETURN_NAMES = ("edit_plan", "cuts")
    FUNCTION = "trim"
    CATEGORY = "Norfmare/audio"

    def trim(self, word_data, edit_plan, threshold_s, keep_ms):
        if not edit_plan:
            print("[SilenceFromWords] edit_plan is empty, passing through.")
            return (edit_plan, 0)
        if not word_data:
            print("[SilenceFromWords] word_data is empty, passing through.")
            return (edit_plan, 0)

        # defensive: make sure we got word dicts, not the markup string or chunks
        first = word_data[0]
        if not isinstance(first, dict) or "start" not in first or "end" not in first:
            raise TypeError(
                "SilenceFromWords.word_data is the wrong type.\n"
                "Expected: list of word dicts with 'text','start','end' "
                "(the 'word_data' output of Timecoded Transcribe).\n"
                "Fix: wire Timecoded Transcribe's 'word_data' output here."
            )

        keep_s = keep_ms / 1000.0
        n = len(word_data)
        new_plan = []
        cuts = 0
        removed = 0.0
        prev_idx = None

        for entry in edit_plan:
            if entry.get("type") == "word":
                idx = int(entry["index"])
                # only consecutive kept words share a span; a non-consecutive
                # jump already breaks the run, so the Slicer drops that gap itself.
                if (prev_idx is not None and idx == prev_idx + 1
                        and 0 <= prev_idx < n and 0 <= idx < n):
                    try:
                        gap = float(word_data[idx]["start"]) - float(word_data[prev_idx]["end"])
                    except (KeyError, TypeError, ValueError):
                        gap = 0.0
                    if gap > threshold_s:
                        new_plan.append({"type": "gap", "seconds": keep_s})
                        cuts += 1
                        removed += max(0.0, gap - keep_s)
                new_plan.append(entry)
                prev_idx = idx
            else:
                # preserve user-inserted [GAP:N] (and anything else). It already
                # ends a run, so we never bridge a silence check across it.
                new_plan.append(entry)
                prev_idx = None

        print(f"[SilenceFromWords] {cuts} pause(s) > {threshold_s:.2f}s cut, "
              f"~{removed:.1f}s removed, {keep_ms}ms left in each.")
        return (new_plan, cuts)


NODE_CLASS_MAPPINGS = {
    "SilenceFromWordsNorfmare": SilenceFromWordsNorfmare,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SilenceFromWordsNorfmare": "Silence From Words (Norfmare)",
}
