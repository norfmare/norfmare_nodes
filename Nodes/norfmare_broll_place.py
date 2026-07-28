"""
Norfmare B-roll Place
=====================

Takes your base (talking-head) video, the markup plan from NorfmareBrollPlan, and
a folder of numbered clips, and lays each clip onto its span in a single ffmpeg
pass. Base audio (your voiceover) is always preserved.

The plan is plain text:
    broll_000 | 5.00 - 8.00
    <prompt — ignored here, only the header matters for placing>
    broll_001 | 14.00 - 17.00
    ...
For each header, Place looks in broll_dir for that file: broll_000.mp4,
broll_001.mp4, ... (any common video extension). The number is the whole linkage.
(If you hand the plan as JSON instead, it still reads it — but markup is the path.)

Modes:
- "replace": full-frame cutaway. The b-roll fills the screen for its span, then
  cuts back to the base. Classic talking-head b-roll.
- "overlay": picture-in-picture in a corner over the base.

Needs ffmpeg + ffprobe. ComfyUI-VideoHelperSuite bundles a copy; if they aren't
on PATH, set ffmpeg_path / ffprobe_path to the binaries.

Drop this file in your Nodes/ folder.
"""

import json
import glob
import os
import re
import subprocess


_POS = {
    "top-left":     ("20", "20"),
    "top-right":    ("W-w-20", "20"),
    "bottom-left":  ("20", "H-h-20"),
    "bottom-right": ("W-w-20", "H-h-20"),
}

_HEADER_RE = re.compile(
    r"^\s*broll_(\d+)\s*\|\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$"
)


def _parse_plan(text):
    """Return list of (index, start, end). Accepts markup or, as a fallback, JSON."""
    text = (text or "").strip()
    if not text:
        return []

    # JSON fallback (only if it clearly looks like a JSON array)
    if text[0] == "[":
        try:
            data = json.loads(text)
            out = []
            for it in data:
                out.append((int(it["index"]), float(it["start"]), float(it["end"])))
            return out
        except Exception:
            pass  # fall through to markup

    entries = []
    cur = None  # (index, start, end)
    for raw in text.splitlines():
        m = _HEADER_RE.match(raw)
        if m:
            if cur is not None:
                entries.append(cur)
            cur = (int(m.group(1)), float(m.group(2)), float(m.group(3)))
        # any other line (prompt text, comments, blanks) is ignored for placing
    if cur is not None:
        entries.append(cur)
    return entries


def _probe(ffprobe, path):
    cmd = [
        ffprobe, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-show_entries", "format=duration",
        "-of", "json", path,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    w = int(info["streams"][0]["width"])
    h = int(info["streams"][0]["height"])
    dur = float(info.get("format", {}).get("duration", 0.0) or 0.0)
    return w, h, dur


def _find_clip(broll_dir, index):
    matches = sorted(glob.glob(os.path.join(broll_dir, f"broll_{index:03d}.*")))
    for m in matches:
        if m.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")):
            return m
    return matches[0] if matches else None


def _run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = proc.stderr[-1500:] if proc.stderr else "(no stderr)"
        raise RuntimeError("ffmpeg failed:\n" + tail)


class NorfmareBrollPlace:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_video": ("STRING", {"default": ""}),
                "broll_plan": ("STRING", {"multiline": True, "default": ""}),
                "broll_dir": ("STRING", {"default": ""}),
            },
            "optional": {
                "output_path": ("STRING", {"default": ""}),
                "mode": (["replace", "overlay"], {"default": "replace"}),
                "overlay_scale": ("FLOAT", {"default": 0.4, "min": 0.1, "max": 1.0, "step": 0.05}),
                "overlay_position": (list(_POS.keys()), {"default": "bottom-right"}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 51}),
                "ffmpeg_path": ("STRING", {"default": "ffmpeg"}),
                "ffprobe_path": ("STRING", {"default": "ffprobe"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("output_path",)
    FUNCTION = "place"
    CATEGORY = "Norfmare/Broll"

    def place(self, base_video, broll_plan, broll_dir, output_path="",
              mode="replace", overlay_scale=0.4, overlay_position="bottom-right",
              crf=18, ffmpeg_path="ffmpeg", ffprobe_path="ffprobe"):

        if not base_video or not os.path.isfile(base_video):
            raise ValueError(f"NorfmareBrollPlace: base_video not found: {base_video}")

        if not output_path:
            root, _ = os.path.splitext(base_video)
            output_path = root + "_broll.mp4"
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # resolve each planned span to a numbered clip in broll_dir
        spans = []
        for idx, s, e in _parse_plan(broll_plan):
            if e <= s:
                continue
            clip = _find_clip(broll_dir, idx) if broll_dir else None
            if clip is None:
                print(f"[NorfmareBrollPlace] no clip broll_{idx:03d}.* in broll_dir, "
                      f"skipping span {s}-{e}")
                continue
            spans.append((s, e, clip))

        # nothing to place -> copy base through so the graph still yields a file
        if not spans:
            _run([ffmpeg_path, "-y", "-i", base_video, "-c", "copy", output_path])
            print("[NorfmareBrollPlace] no spans placed; copied base video.")
            return (output_path,)

        W, H, _ = _probe(ffprobe_path, base_video)

        cmd = [ffmpeg_path, "-y", "-i", base_video]
        for _, _, clip in spans:
            cmd += ["-i", clip]

        filters = []
        for k, (s, e, _) in enumerate(spans):
            src = f"{k + 1}:v"          # input 0 is the base; clips start at 1
            label = f"c{k}"
            if mode == "overlay":
                ow = max(2, int(round(W * overlay_scale)))
                filters.append(
                    f"[{src}]scale={ow}:-2,setpts=PTS-STARTPTS+{s}/TB[{label}]"
                )
            else:  # replace -> fill frame, cropping overflow
                filters.append(
                    f"[{src}]scale={W}:{H}:force_original_aspect_ratio=increase,"
                    f"crop={W}:{H},setpts=PTS-STARTPTS+{s}/TB[{label}]"
                )

        prev = "0:v"
        for k, (s, e, _) in enumerate(spans):
            out = f"v{k}"
            if mode == "overlay":
                x, y = _POS[overlay_position]
                xy = f"x={x}:y={y}:"
            else:
                xy = ""
            filters.append(
                f"[{prev}][c{k}]overlay={xy}enable='between(t,{s},{e})'[{out}]"
            )
            prev = out

        filter_complex = ";".join(filters)
        cmd += [
            "-filter_complex", filter_complex,
            "-map", f"[{prev}]",
            "-map", "0:a?",
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            output_path,
        ]

        _run(cmd)
        print(f"[NorfmareBrollPlace] placed {len(spans)} clip(s) -> {output_path}")
        return (output_path,)


NODE_CLASS_MAPPINGS = {"NorfmareBrollPlace": NorfmareBrollPlace}
NODE_DISPLAY_NAME_MAPPINGS = {"NorfmareBrollPlace": "Norfmare B-roll Place"}
