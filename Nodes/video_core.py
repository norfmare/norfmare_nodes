"""Norfmare video editing — flattened core logic.

Consolidated from what was the video/core package so it lives as a single
flat module alongside aroll_core.py etc. No subpackage, no nested imports.
"""
from __future__ import annotations

import json
import logging
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
import wave
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger("norfmare_video")
# flattened modules called ffmpeg helpers as ff.<fn>; point ff at this module
ff = sys.modules[__name__]


# ======================= data_model =======================
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class EventType(Enum):
    # Implemented in v1
    CUT = "CUT"
    KEEP = "KEEP"
    REMOVE = "REMOVE"
    REORDER = "REORDER"
    # Reserved: parse + validate, but ApplyVideoMarkup rejects for now
    ZOOM = "ZOOM"
    BROLL = "BROLL"
    TEXT = "TEXT"
    CROSSFADE = "CROSSFADE"


# Event types ApplyVideoMarkup can actually render in v1
V1_SUPPORTED = {EventType.KEEP, EventType.REMOVE, EventType.CUT, EventType.REORDER, EventType.ZOOM}


@dataclass(frozen=True)
class MediaSource:
    """Handle to a video or audio file. Holds metadata only, never frame data."""

    path: Path
    duration_s: float
    fps: float
    width: int
    height: int
    has_audio: bool
    video_codec: str
    audio_codec: Optional[str] = None
    has_video: bool = True

    def summary(self) -> str:
        a = self.audio_codec if self.has_audio else "none"
        if not self.has_video:
            return f"{self.path.name} | AUDIO ONLY | {self.duration_s:.3f}s | a:{a}"
        return (
            f"{self.path.name} | {self.width}x{self.height} @ {self.fps:.3f}fps "
            f"| {self.duration_s:.3f}s | v:{self.video_codec} a:{a}"
        )


@dataclass(frozen=True)
class Event:
    """One parsed markup event."""

    type: EventType
    start_s: float
    end_s: Optional[float]          # None for point events (CUT, CROSSFADE)
    args: dict[str, str]            # raw key=value pairs
    block_id: Optional[str]
    source_line: int                # 1-based line number for error messages

    @property
    def is_ranged(self) -> bool:
        return self.end_s is not None

    @property
    def duration_s(self) -> float:
        if self.end_s is None:
            return 0.0
        return self.end_s - self.start_s


@dataclass
class Block:
    """A contiguous segment of source media, identified for reordering."""

    block_id: str
    start_s: float
    end_s: float
    text: Optional[str] = None


@dataclass
class Timeline:
    """Parsed markup bound to a source. The editing intermediate."""

    source: MediaSource
    events: list[Event]
    blocks: list[Block] = field(default_factory=list)

    def events_of(self, *types: EventType) -> list[Event]:
        wanted = set(types)
        return [e for e in self.events if e.type in wanted]

# ======================= timecode =======================
def parse_timecode(tc: str) -> float:
    """Parse a timecode string into float seconds.

    Accepts HH:MM:SS.mmm, MM:SS.mmm, or plain seconds.
    Raises ValueError with a clear message on bad input.
    """
    tc = tc.strip()
    if not tc:
        raise ValueError("empty timecode")
    parts = tc.split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
    except ValueError as e:
        raise ValueError(f"bad timecode {tc!r}: {e}") from e
    raise ValueError(f"bad timecode {tc!r}: too many ':' parts")


def format_timecode(seconds: float) -> str:
    """Format float seconds as HH:MM:SS.mmm."""
    if seconds < 0:
        raise ValueError(f"negative time {seconds}")
    total_ms = round(seconds * 1000)
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

# ======================= ffmpeg_runner =======================
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

log = logging.getLogger("norfmare_video")


class FFmpegError(RuntimeError):
    pass


def _require_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FFmpegError(
            f"{name} not found on PATH. Install ffmpeg and ensure it is on PATH."
        )
    return path


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    log.debug("run: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-8:]
        raise FFmpegError(
            f"command failed (exit {proc.returncode}): {' '.join(cmd[:3])} ...\n"
            + "\n".join(tail)
        )
    return proc


def probe(path: Path) -> dict:
    """Run ffprobe and return parsed JSON metadata."""
    ffprobe = _require_binary("ffprobe")
    if not path.exists():
        raise FFmpegError(f"file not found: {path}")
    proc = _run(
        [
            ffprobe,
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    return json.loads(proc.stdout)


def probe_keyframes(path: Path) -> list[float]:
    """Return keyframe (I-frame) presentation timestamps in seconds.

    Used only by hybrid cutting (Phase 4). Lazy: callers invoke this only
    when needed because it decodes packet headers across the whole file.
    """
    ffprobe = _require_binary("ffprobe")
    proc = _run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-skip_frame", "nokey",
            "-show_entries", "frame=pts_time",
            "-of", "csv=p=0",
            str(path),
        ]
    )
    out = []
    for line in proc.stdout.splitlines():
        line = line.strip().rstrip(",")
        if line:
            try:
                out.append(float(line))
            except ValueError:
                continue
    return out


def cut_streamcopy(src: Path, start_s: float, end_s: float, out: Path) -> None:
    """Stream-copy cut. Fast and lossless but snaps to keyframes."""
    ff = _require_binary("ffmpeg")
    _run(
        [
            ff, "-y",
            "-ss", f"{start_s:.3f}",
            "-to", f"{end_s:.3f}",
            "-i", str(src),
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            str(out),
        ]
    )


def cut_reencode(
    src: Path,
    start_s: float,
    end_s: float,
    out: Path,
    vcodec: str = "libx264",
    crf: int = 18,
    preset: str = "medium",
    vf: str = "",
) -> None:
    """Re-encode cut. Frame-accurate but slower. Optional video filter (vf)."""
    ff = _require_binary("ffmpeg")
    cmd = [
        ff, "-y",
        "-ss", f"{start_s:.3f}",
        "-to", f"{end_s:.3f}",
        "-i", str(src),
        "-c:v", vcodec,
    ]
    if vf:
        cmd += ["-vf", vf]
    if vcodec == "h264_nvenc":
        cmd += ["-preset", "p4", "-cq", str(crf)]
    else:
        cmd += ["-crf", str(crf), "-preset", preset]
    cmd += ["-c:a", "aac", "-b:a", "192k", str(out)]
    _run(cmd)


def concat(chunks: list[Path], out: Path, work_dir: Path) -> None:
    """Concatenate chunks with the concat demuxer (stream-copy)."""
    if not chunks:
        raise FFmpegError("nothing to concat: chunk list is empty")
    ff = _require_binary("ffmpeg")
    list_file = work_dir / "concat_list.txt"
    with list_file.open("w") as f:
        for c in chunks:
            # concat demuxer needs escaped single quotes
            safe = str(c.resolve()).replace("'", r"'\''")
            f.write(f"file '{safe}'\n")
    _run(
        [
            ff, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            str(out),
        ]
    )


def mux(video: Path, audio: Path, out: Path) -> None:
    """Mux a video track with a separate audio track."""
    ff = _require_binary("ffmpeg")
    _run(
        [
            ff, "-y",
            "-i", str(video),
            "-i", str(audio),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(out),
        ]
    )


def cut_audio(src: Path, start_s: float, end_s: float, out: Path) -> None:
    """Cut an audio segment to a PCM wav (frame-accurate, re-encoded)."""
    ff = _require_binary("ffmpeg")
    _run([
        ff, "-y",
        "-ss", f"{start_s:.3f}",
        "-to", f"{end_s:.3f}",
        "-i", str(src),
        "-vn", "-c:a", "pcm_s16le",
        str(out),
    ])


def export_audio(src_wav: Path, out: Path, fmt: str = "wav") -> None:
    """Write the edited audio as wav (pcm) or mp3 (libmp3lame)."""
    ff = _require_binary("ffmpeg")
    if fmt == "mp3":
        _run([ff, "-y", "-i", str(src_wav), "-c:a", "libmp3lame", "-q:a", "2", str(out)])
    else:
        _run([ff, "-y", "-i", str(src_wav), "-c:a", "pcm_s16le", str(out)])


def waveform_video(
    src_audio: Path,
    out: Path,
    width: int = 1280,
    height: int = 720,
    color: str = "0x00d0ff",
    bg: str = "0x0a0a12",
) -> None:
    """Render a simple waveform animation over a solid background, muxed with audio."""
    ff = _require_binary("ffmpeg")
    fc = (
        f"color=c={bg}:s={width}x{height}:r=30[bg];"
        f"[0:a]showwaves=s={width}x{height}:mode=cline:colors={color}:rate=30[w];"
        f"[bg][w]overlay=shortest=1,format=yuv420p[v]"
    )
    _run([
        ff, "-y", "-i", str(src_audio),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "0:a",
        "-c:v", "libx264", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", str(out),
    ])

# ======================= filters =======================
def _window_term(a: float, b: float, scale: float, ramp_s: float) -> str:
    # ffmpeg min() is binary only, so nest it: min(min(ramp_in, ramp_out), 1)
    # 0 outside [a,b], ramps 0->1 entering, 1->0 leaving.
    inner = f"min(min((t-{a:.3f})/{ramp_s:.3f}\\,({b:.3f}-t)/{ramp_s:.3f})\\,1)"
    w = f"clip({inner}\\,0\\,1)"
    return f"({scale:.4f}-1)*{w}"


def build_zoom_vf(
    width: int,
    height: int,
    zooms_rel: list[tuple[float, float, float]],
    target_x: float = 0.5,
    target_y: float = 0.5,
    ramp_s: float = 0.25,
) -> str:
    """Filter for one chunk that may contain several zoom windows.

    zooms_rel: list of (start_rel, end_rel, scale) in chunk-relative seconds.
    Overlapping windows combine by taking the strongest (max) zoom active.
    """
    if not zooms_rel:
        return ""
    terms = [_window_term(a, b, s, ramp_s) for (a, b, s) in zooms_rel]
    factor = terms[0]
    for t in terms[1:]:
        factor = f"max({factor}\\,{t})"
    Z = f"(1+{factor})"
    tx = min(1.0, max(0.0, target_x))
    ty = min(1.0, max(0.0, target_y))
    # Animate scale per-frame (eval=frame), then crop a fixed output window.
    # crop width/height are static (allowed); crop x/y are per-frame (allowed).
    sw = f"trunc(iw*{Z}/2)*2"
    sh = f"trunc(ih*{Z}/2)*2"
    return (
        f"scale=w={sw}:h={sh}:eval=frame:flags=bicubic,"
        f"crop={width}:{height}:(in_w-{width})*{tx:.4f}:(in_h-{height})*{ty:.4f},"
        f"setsar=1"
    )

# ======================= markup =======================
import shlex
from typing import Optional


# Point events carry a single timecode, not a range.
POINT_EVENTS = {EventType.CUT, EventType.CROSSFADE}


class MarkupError(ValueError):
    """Raised on a malformed markup line. Carries the 1-based line number."""

    def __init__(self, line_no: int, message: str, raw: str = ""):
        self.line_no = line_no
        self.raw = raw
        super().__init__(f"line {line_no}: {message}" + (f"  ->  {raw!r}" if raw else ""))


def _parse_args(tokens: list[str], line_no: int, raw: str) -> dict[str, str]:
    args: dict[str, str] = {}
    for tok in tokens:
        if "=" not in tok:
            raise MarkupError(line_no, f"expected key=value, got {tok!r}", raw)
        key, _, value = tok.partition("=")
        key = key.strip()
        if not key:
            raise MarkupError(line_no, f"empty key in {tok!r}", raw)
        args[key] = value
    return args


def parse_line(raw: str, line_no: int) -> Optional[Event]:
    """Parse one line into an Event, or None for blank/comment lines."""
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        return None

    # shlex keeps quoted values (e.g. content="Bergen, 2026") as one token
    try:
        tokens = shlex.split(stripped)
    except ValueError as e:
        raise MarkupError(line_no, f"could not tokenize: {e}", raw) from e

    if len(tokens) < 2:
        raise MarkupError(line_no, "expected '<timerange> <EVENT_TYPE> ...'", raw)

    timerange, type_tok, *arg_tokens = tokens

    # Resolve event type
    try:
        etype = EventType(type_tok.upper())
    except ValueError:
        valid = ", ".join(t.value for t in EventType)
        raise MarkupError(
            line_no, f"unknown event type {type_tok!r}. Valid: {valid}", raw
        )

    # Parse timerange
    start_s, end_s = _split_timerange(timerange, etype, line_no, raw)

    args = _parse_args(arg_tokens, line_no, raw)
    block_id = args.get("block_id")

    return Event(
        type=etype,
        start_s=start_s,
        end_s=end_s,
        args=args,
        block_id=block_id,
        source_line=line_no,
    )


def _split_timerange(
    timerange: str, etype: EventType, line_no: int, raw: str
) -> tuple[float, Optional[float]]:
    is_point = etype in POINT_EVENTS

    # A range uses "start-end". Because timecodes never contain '-', any '-'
    # is the range separator.
    if "-" in timerange:
        if is_point:
            raise MarkupError(
                line_no, f"{etype.value} is a point event, expected a single timecode", raw
            )
        left, _, right = timerange.partition("-")
        try:
            start_s = parse_timecode(left)
            end_s = parse_timecode(right)
        except ValueError as e:
            raise MarkupError(line_no, str(e), raw) from e
        if end_s <= start_s:
            raise MarkupError(
                line_no, f"end ({end_s}) must be greater than start ({start_s})", raw
            )
        return start_s, end_s

    # Single timecode
    try:
        start_s = parse_timecode(timerange)
    except ValueError as e:
        raise MarkupError(line_no, str(e), raw) from e
    if is_point:
        return start_s, None
    raise MarkupError(
        line_no, f"{etype.value} is a ranged event, expected 'start-end'", raw
    )


def parse_markup(text: str) -> list[Event]:
    """Parse a full markup document into a list of Events.

    Raises MarkupError on the first malformed line. Auto-assigns block_id
    bNN to ranged events that lack one, in order of appearance.
    """
    events: list[Event] = []
    auto = 0
    for i, raw in enumerate(text.splitlines(), start=1):
        ev = parse_line(raw, i)
        if ev is None:
            continue
        if ev.is_ranged and ev.block_id is None:
            auto += 1
            bid = f"b{auto:02d}"
            ev = Event(
                type=ev.type,
                start_s=ev.start_s,
                end_s=ev.end_s,
                args={**ev.args, "block_id": bid},
                block_id=bid,
                source_line=ev.source_line,
            )
        events.append(ev)
    return events


def build_timeline(text: str, source: MediaSource) -> Timeline:
    return Timeline(source=source, events=parse_markup(text))


def serialize_event(ev: Event) -> str:
    if ev.is_ranged:
        tr = f"{format_timecode(ev.start_s)}-{format_timecode(ev.end_s)}"
    else:
        tr = format_timecode(ev.start_s)
    parts = [tr, ev.type.value]
    for key, value in ev.args.items():
        if any(c.isspace() for c in value):
            parts.append(f'{key}="{value}"')
        else:
            parts.append(f"{key}={value}")
    return " ".join(parts)


def serialize_timeline(timeline: Timeline) -> str:
    return "\n".join(serialize_event(e) for e in timeline.events) + "\n"

# ======================= silence =======================
from typing import Any



def _seg_bounds(seg: Any) -> tuple[float, float]:
    if isinstance(seg, dict):
        return float(seg["start"]), float(seg["end"])
    return float(seg.start), float(seg.end)


def silence_removals_from_transcript(
    segments: list[Any],
    min_silence_s: float,
    keep_padding_ms: int = 150,
) -> list[Event]:
    """Return REMOVE events for inter-segment gaps exceeding min_silence_s."""
    pad = keep_padding_ms / 1000.0
    events: list[Event] = []
    block = 0

    ordered = sorted(segments, key=lambda s: _seg_bounds(s)[0])
    for prev, nxt in zip(ordered, ordered[1:]):
        _, prev_end = _seg_bounds(prev)
        nxt_start, _ = _seg_bounds(nxt)
        gap = nxt_start - prev_end
        if gap < min_silence_s:
            continue
        start = prev_end + pad
        end = nxt_start - pad
        if end <= start:
            # padding consumed the whole gap; nothing safe to remove
            continue
        block += 1
        bid = f"sil{block:02d}"
        events.append(
            Event(
                type=EventType.REMOVE,
                start_s=start,
                end_s=end,
                args={"reason": "silence", "block_id": bid},
                block_id=bid,
                source_line=0,
            )
        )
    return events


def silence_markup_from_transcript(
    segments: list[Any],
    min_silence_s: float,
    keep_padding_ms: int = 150,
) -> str:
    events = silence_removals_from_transcript(segments, min_silence_s, keep_padding_ms)
    if not events:
        return "# no silences exceeded the threshold\n"
    header = (
        f"# silence pass: min_silence_s={min_silence_s} "
        f"keep_padding_ms={keep_padding_ms}\n"
    )
    return header + "\n".join(serialize_event(e) for e in events) + "\n"

# ======================= segment_edit =======================
import json
from typing import Any



def _seg_bounds(seg: Any) -> tuple[float, float]:
    if isinstance(seg, dict):
        return float(seg["start"]), float(seg["end"])
    return float(seg.start), float(seg.end)


def build_markup(
    transcript_json: str,
    edits_json: str,
    auto_remove_silence: bool = True,
    min_silence_s: float = 0.6,
    keep_padding_ms: int = 150,
) -> str:
    """Produce a markup document from a transcript + the UI's edit blob.

    edits_json shape: {"removed": [int, ...]}  (segment indices to cut)
    Unknown / out-of-range indices are ignored safely.
    """
    try:
        segments = json.loads(transcript_json or "[]")
    except json.JSONDecodeError as e:
        raise ValueError(f"transcript_json is not valid JSON: {e}") from e
    if not isinstance(segments, list):
        raise ValueError("transcript_json must be a list of segments")

    try:
        edits = json.loads(edits_json or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"edits_json is not valid JSON: {e}") from e
    removed = set(int(i) for i in edits.get("removed", []))

    events: list[Event] = []

    if auto_remove_silence:
        events.extend(
            silence_removals_from_transcript(segments, min_silence_s, keep_padding_ms)
        )

    for i, seg in enumerate(segments):
        if i not in removed:
            continue
        start, end = _seg_bounds(seg)
        if end <= start:
            continue
        bid = f"seg{i:03d}"
        events.append(
            Event(
                type=EventType.REMOVE,
                start_s=start,
                end_s=end,
                args={"reason": "segment", "block_id": bid},
                block_id=bid,
                source_line=0,
            )
        )

    events.sort(key=lambda e: e.start_s)
    if not events:
        return "# nothing marked for removal\n"

    header = (
        f"# transcript editor: {len(removed)} segment(s) removed, "
        f"auto_silence={'on' if auto_remove_silence else 'off'}\n"
    )
    return header + "\n".join(serialize_event(e) for e in events) + "\n"

# ======================= transcribe =======================
import json
from pathlib import Path
from typing import Any



def run_whisper(
    wav_path: Path,
    model_size: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
    language: str | None = None,
    word_timestamps: bool = False,
    vad_filter: bool = True,
    condition_on_previous_text: bool = False,
) -> list[dict]:
    """Run faster-whisper and return a list of segment dicts.

    vad_filter runs Silero VAD first so whisper only sees actual speech —
    this kills the hallucinations on music/gameplay/silence ("Teksting av
    Nicolai Winther", "Thanks for watching!"). condition_on_previous_text
    off stops the stuck-repetition loops on messy audio. Timestamps stay
    on the original timeline either way.

    Falls back to CPU/int8 if the requested device fails to initialise.
    Imported lazily so this module loads without faster-whisper present.
    """
    from faster_whisper import WhisperModel  # lazy

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception:
        # graceful fallback so a bad device/compute combo doesn't hard-crash
        model = WhisperModel(model_size, device="cpu", compute_type="int8")

    kwargs: dict[str, Any] = {
        "word_timestamps": word_timestamps,
        "condition_on_previous_text": condition_on_previous_text,
    }
    if vad_filter:
        kwargs["vad_filter"] = True
        kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
    if language:
        kwargs["language"] = language

    segments, _info = model.transcribe(str(wav_path), **kwargs)
    out: list[dict] = []
    for seg in segments:
        entry = {
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text.strip(),
        }
        if word_timestamps and getattr(seg, "words", None):
            entry["words"] = [
                {"start": float(w.start), "end": float(w.end), "word": w.word}
                for w in seg.words
                if w.start is not None and w.end is not None
            ]
        out.append(entry)
    return out


def segments_to_json(segments: list[dict]) -> str:
    """Compact JSON the silence/reorder nodes can read."""
    return json.dumps(segments, ensure_ascii=False)


def segments_to_text(segments: list[dict]) -> str:
    """Human-readable timecoded transcript for review."""
    lines = []
    for s in segments:
        lines.append(f"[{format_timecode(s['start'])}] {s['text']}")
    return "\n".join(lines) + ("\n" if lines else "")

# ======================= audio_extract =======================
import wave
from pathlib import Path

import numpy as np



def extract_audio_wav(
    src: Path,
    out_wav: Path,
    sample_rate: int = 16000,
    mono: bool = True,
) -> Path:
    """Extract the audio track of a video/audio file to a PCM wav."""
    ffbin = ff._require_binary("ffmpeg")
    if not src.exists():
        raise ff.FFmpegError(f"file not found: {src}")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffbin, "-y",
        "-i", str(src),
        "-vn",
        "-ac", "1" if mono else "2",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    ff._run(cmd)
    if not out_wav.exists():
        raise ff.FFmpegError(f"extraction produced no file: {out_wav}")
    return out_wav


def read_wav_as_array(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM wav into a float32 array shaped [channels, samples]."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sampwidth = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ff.FFmpegError(f"unsupported wav sample width: {sampwidth} bytes")
    # de-interleave into [channels, samples]
    data = data.reshape(-1, ch).T
    return data, sr


def array_to_comfy_audio(data: np.ndarray, sample_rate: int) -> dict:
    """Wrap a [channels, samples] array as ComfyUI AUDIO (torch imported lazily)."""
    import torch

    waveform = torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)  # [1, ch, samples]
    return {"waveform": waveform, "sample_rate": int(sample_rate)}

# ======================= validate =======================
# small tolerance for rounding at the tail of a clip
_EPS = 0.12


def validate_events(
    events: list[Event],
    duration_s: float,
    segment_count: int | None = None,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    known_blocks = {e.block_id for e in events if e.block_id}

    for ev in events:
        where = f"line {ev.source_line}" if ev.source_line else f"{ev.type.value}"

        # timecode bounds
        if ev.start_s < -_EPS:
            errors.append(f"{where}: start time {ev.start_s:.3f}s is negative")
        if ev.start_s > duration_s + _EPS:
            errors.append(
                f"{where}: start {ev.start_s:.3f}s is past video end ({duration_s:.3f}s)"
            )
        if ev.is_ranged:
            if ev.end_s > duration_s + _EPS:
                errors.append(
                    f"{where}: end {ev.end_s:.3f}s is past video end ({duration_s:.3f}s)"
                )
            if ev.end_s <= ev.start_s:
                errors.append(
                    f"{where}: end {ev.end_s:.3f}s must be greater than start {ev.start_s:.3f}s"
                )

        # REORDER target must exist
        if ev.type == EventType.REORDER:
            tgt = ev.args.get("target_after")
            if tgt and tgt not in known_blocks:
                errors.append(
                    f"{where}: REORDER target_after={tgt!r} refers to a block_id "
                    f"that doesn't exist in this markup"
                )

        # renderable?
        if ev.type not in V1_SUPPORTED:
            warnings.append(
                f"{where}: {ev.type.value} is not rendered by the current engine yet "
                f"— this line will be skipped"
            )

    return errors, warnings


def split_renderable(events: list[Event]) -> tuple[list[Event], list[Event]]:
    """Partition into (renderable, skipped) by current engine support."""
    renderable = [e for e in events if e.type in V1_SUPPORTED]
    skipped = [e for e in events if e.type not in V1_SUPPORTED]
    return renderable, skipped

# ======================= chatbot_spec =======================
SPEC_PROMPT = r"""You are a video editor working through a markup language. You are given a
TRANSCRIPT of a video: a numbered list of spoken segments, each with a start
time, an end time, and the text. Your job is to output EDIT MARKUP — a list of
instructions that a renderer will apply to the original video. You are NOT
rewriting the video or inventing new footage. You can only keep, drop, and
reorder pieces of what already exists, using their timecodes.

## Output rules (important)

- Output ONLY markup lines. No explanation, no prose, no code fences.
- One instruction per line.
- Every timecode MUST come from the transcript and MUST be within the video.
- Use the format SS.mmm or MM:SS.mmm or HH:MM:SS.mmm (e.g. 5.2, 01:13.400).
- If you are unsure, prefer keeping a segment over cutting it.

## The two ways to edit

You will use ONE of these two styles, not both:

### Style A — REMOVE (keep everything, cut specific parts)
Best when the video is mostly fine and you just want to trim.
List the spans to cut. Everything else stays, in its original order.

    5.20-7.80 REMOVE reason=filler
    12.00-14.50 REMOVE reason=bad_take

### Style B — KEEP (rebuild the video from chosen pieces)
Best when you want to reorder, or keep only the good parts.
List the spans to KEEP, IN THE ORDER THEY SHOULD PLAY. The renderer plays
them in the exact order you write them. To reorder, change the order of lines.
Anything not listed is dropped.

    # a stronger open: hook first, then context
    30.00-34.20 KEEP
    0.00-12.00 KEEP
    40.10-58.30 KEEP

## How to handle common requests

- "Remove filler words / um / uh": find segments whose text is just a filler
  and REMOVE their span. (Whole-word removal is most reliable; cutting a single
  word from the middle of a long segment may be imprecise.)
- "Cut the rambling / bad takes": REMOVE those spans, reason=bad_take.
- "Tighten it up": REMOVE the weakest spans.
- "Reorder for a stronger opening / better flow": use Style B, KEEP lines in
  the new order. Do not split a setup from its punchline. Keep pronoun and
  reference chains valid (don't move a "this" before the thing it refers to).
- "Make it shorter to N seconds": prefer Style B, KEEP only the strongest spans
  that add up to about N seconds.

## Emphasis effects (these now work)

You may add these on top of your cuts, on a time range:

    14.20-16.00 ZOOM scale=1.15                 # gentle punch-in for emphasis
    22.50-24.00 ZOOM scale=1.3 target_x=0.5 target_y=0.4   # off-center punch

ZOOM crops in and scales back, ramping in/out over its range — good for
landing a point or a punchline. scale 1.1-1.4 reads as natural; higher gets
aggressive. target_x/target_y (0..1) aim the zoom; default is centered.

## Reserved (do NOT use yet — the renderer ignores these for now)

    22.50-23.10 SHAKE intensity=0.4    # camera shake on a punchline
    8.00-10.00 TEXT content="Bergen"   # on-screen text
    40.00-44.00 SPEED rate=1.5         # speed up a boring stretch

## If you are told your markup had errors

You will sometimes get an error list (e.g. "timecode past video end",
"REORDER target doesn't exist"). Fix exactly those lines and output the full
corrected markup again. Do not add commentary.

---

Below is the transcript. Read the user's editing request, then output only the
markup.

TRANSCRIPT:
"""


def _format_transcript_for_prompt(segments: list[dict]) -> str:

    lines = []
    for i, s in enumerate(segments):
        start = format_timecode(float(s["start"]))
        end = format_timecode(float(s["end"]))
        text = str(s.get("text", "")).strip()
        lines.append(f"[{i}] {start}-{end}  {text}")
    return "\n".join(lines)


def build_chatbot_prompt(transcript_json: str) -> str:
    """Spec prompt + the embedded transcript, ready to paste into any chatbot."""
    import json

    try:
        segments = json.loads(transcript_json or "[]")
    except json.JSONDecodeError as e:
        raise ValueError(f"transcript_json is not valid JSON: {e}") from e
    if not isinstance(segments, list):
        raise ValueError("transcript_json must be a list of segments")
    return SPEC_PROMPT + _format_transcript_for_prompt(segments) + "\n"

# ======================= shorts_spec =======================
SHORTS_PROMPT = r"""You are a short-form video editor. You are given a TRANSCRIPT of a longer
video: a numbered list of spoken segments, each with a start time, an end time,
and the text. Your job is to find the moments that would make the strongest
standalone short clips (for YouTube Shorts / TikTok / Reels) and output them as
SHORT lines. You are NOT rewriting anything — you only pick time ranges.

## What makes a good short
- Self-contained: it makes sense to someone who hasn't seen the rest.
- Has a hook early and a payoff — a complete thought, story, joke, or insight.
- Strong on its own: surprising, funny, useful, or emotionally punchy.
- Don't pick filler, setup with no payoff, or rambling.

## Output format — ONLY these lines, nothing else
One line per short:

    SHORT <start>-<end> title="<short descriptive title>"

Example:

    SHORT 02:14.300-02:51.800 title="Why Bergen runs on hydro"
    SHORT 07:05.000-07:48.500 title="The seagull bit"

Rules:
- Use timecodes from the transcript (SS.mmm, MM:SS.mmm, or HH:MM:SS.mmm).
- Each short must be between {min_s} and {max_s} seconds long.
- Start and end on natural sentence boundaries — begin at the start of a
  sentence, end at the end of one. (The tool will fine-tune the exact cut to the
  nearest boundary, so approximate is fine, but aim for clean edges.)
- Output as many shorts as the video genuinely supports — could be 1, could be
  10. Quality over quantity. Don't force weak ones.
- No commentary, no explanation, no code fences. Only SHORT lines.

Below is the transcript. Output only SHORT lines.

TRANSCRIPT:
"""


def build_shorts_prompt(transcript_json: str, min_s: float = 15.0, max_s: float = 180.0) -> str:
    import json

    try:
        segments = json.loads(transcript_json or "[]")
    except json.JSONDecodeError as e:
        raise ValueError(f"transcript_json is not valid JSON: {e}") from e
    if not isinstance(segments, list):
        raise ValueError("transcript_json must be a list of segments")

    def fmt(s):
        sec = float(s)
        m, ss = divmod(sec, 60)
        h, m = divmod(m, 60)
        return f"{int(h):02d}:{int(m):02d}:{ss:06.3f}"

    lines = []
    for i, seg in enumerate(segments):
        lines.append(f"[{i}] {fmt(seg['start'])}-{fmt(seg['end'])}  {str(seg.get('text','')).strip()}")

    head = SHORTS_PROMPT.replace("{min_s}", str(int(min_s))).replace("{max_s}", str(int(max_s)))
    return head + "\n".join(lines) + "\n"

# ======================= shorts =======================
import shlex
from pathlib import Path
from typing import Any



# --------------------------- parsing the LLM picks ---------------------------

def parse_shorts_markup(text: str) -> list[dict]:
    """Parse lines like:  SHORT 02:14.300-02:51.800 title="Hydro power"

    Returns dicts {start, end, title, line}. Raises ValueError on a bad line.
    """
    shorts = []
    for i, raw in enumerate(text.splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        toks = shlex.split(s)
        if not toks or toks[0].upper() != "SHORT":
            raise ValueError(f"line {i}: expected a line starting with SHORT, got {raw!r}")
        if len(toks) < 2:
            raise ValueError(f"line {i}: SHORT needs a timerange, got {raw!r}")
        tr = toks[1]
        if "-" not in tr:
            raise ValueError(f"line {i}: timerange must be start-end, got {tr!r}")
        left, _, right = tr.partition("-")
        try:
            start = parse_timecode(left)
            end = parse_timecode(right)
        except ValueError as e:
            raise ValueError(f"line {i}: {e}") from e
        if end <= start:
            raise ValueError(f"line {i}: end must be after start")
        title = ""
        for t in toks[2:]:
            if t.startswith("title="):
                title = t[len("title="):]
        shorts.append({"start": start, "end": end, "title": title or f"Short", "line": i})
    return shorts


# --------------------------- boundary snapping -------------------------------

def _bounds(seg: Any) -> tuple[float, float]:
    if isinstance(seg, dict):
        return float(seg["start"]), float(seg["end"])
    return float(seg.start), float(seg.end)


def snap_short(
    rough_start: float,
    rough_end: float,
    segments: list[dict],
    min_s: float,
    max_s: float,
) -> tuple[float, float, list[str]]:
    """Snap rough in/out to segment boundaries, clamp to [min_s, max_s]."""
    warnings: list[str] = []
    if not segments:
        return rough_start, rough_end, ["no transcript segments to snap to"]

    segs = sorted(segments, key=lambda s: _bounds(s)[0])
    starts = [_bounds(s)[0] for s in segs]
    ends = [_bounds(s)[1] for s in segs]

    # snap start to the nearest segment start
    si = min(range(len(segs)), key=lambda i: abs(starts[i] - rough_start))
    snapped_start = starts[si]

    # snap end to the nearest segment end that is after the start
    cand = [i for i in range(len(segs)) if ends[i] > snapped_start]
    ei = min(cand, key=lambda i: abs(ends[i] - rough_end))
    snapped_end = ends[ei]

    # enforce minimum: extend end forward segment by segment
    while snapped_end - snapped_start < min_s and ei < len(segs) - 1:
        ei += 1
        snapped_end = ends[ei]
    # enforce maximum: pull end back to last segment end within max
    while snapped_end - snapped_start > max_s and ei > si:
        ei -= 1
        snapped_end = ends[ei]

    dur = snapped_end - snapped_start
    if dur < min_s:
        warnings.append(f"only {dur:.1f}s available — shorter than the {min_s:.0f}s minimum")
    if dur > max_s:
        warnings.append(f"{dur:.1f}s — a single segment exceeds the {max_s:.0f}s maximum")
    return snapped_start, snapped_end, warnings


# --------------------------- ASS caption generation --------------------------

_ALIGN = {"bottom": 2, "center": 5, "top": 8}


def _ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    cs = int(round(seconds * 100))
    h = cs // 360000
    m = (cs % 360000) // 6000
    s = (cs % 6000) // 100
    c = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _hex_to_ass(hex_color: str) -> str:
    """#RRGGBB -> &H00BBGGRR (ASS is AABBGGRR, alpha 00 = opaque)."""
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return "&H00FFFFFF"
    rr, gg, bb = h[0:2], h[2:4], h[4:6]
    return f"&H00{bb}{gg}{rr}".upper()


def _ass_escape(text: str) -> str:
    return text.replace("\n", " ").strip()


def build_ass_text(
    short_segments: list[dict],
    short_start: float,
    style: dict,
    caption_mode: str = "segment",
) -> str:
    res_x = int(style.get("play_res_x", 1080))
    res_y = int(style.get("play_res_y", 1920))
    align = _ALIGN.get(style.get("position", "bottom"), 2)
    primary = _hex_to_ass(style.get("primary_color", "#FFFFFF"))
    outline = _hex_to_ass(style.get("outline_color", "#000000"))
    font = style.get("font_name", "Arial")
    size = int(style.get("font_size", 96))
    ow = float(style.get("outline_width", 4))
    margin_v = int(style.get("margin_v", 220))
    margin_h = int(style.get("margin_h", 80))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {res_x}\n"
        f"PlayResY: {res_y}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Norfmare,{font},{size},{primary},&H000000FF,{outline},&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,{ow},0,{align},{margin_h},{margin_h},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines = []

    def dialogue(a: float, b: float, txt: str):
        txt = _ass_escape(txt)
        if not txt:
            return
        lines.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(b)},Norfmare,,0,0,0,,{txt}")

    for seg in short_segments:
        s0, s1 = _bounds(seg)
        rel_s = s0 - short_start
        rel_e = s1 - short_start
        words = seg.get("words") if isinstance(seg, dict) else None
        if caption_mode == "word" and words:
            for w in words:
                ws = float(w["start"]) - short_start
                we = float(w["end"]) - short_start
                dialogue(ws, we, str(w.get("word", "")).strip())
        else:
            dialogue(rel_s, rel_e, str(seg.get("text", "")) if isinstance(seg, dict) else "")

    return header + "\n".join(lines) + "\n"


# --------------------------- top-level orchestration -------------------------

def _safe_name(title: str, idx: int) -> str:
    keep = "".join(c if c.isalnum() or c in " -_" else "" for c in title).strip()
    keep = keep.replace(" ", "_")[:40] or "short"
    return f"short_{idx:02d}_{keep}"


def plan_and_write_shorts(
    shorts_markup: str,
    segments: list[dict],
    duration_s: float,
    out_dir: Path,
    style: dict,
    min_s: float = 15.0,
    max_s: float = 180.0,
    caption_mode: str = "segment",
    write_captions: bool = True,
    source_path: Path | None = None,
    has_video: bool = True,
    render_clips: bool = True,
    cut_mode: str = "full_reencode",
    encoder: str = "libx264",
    crf: int = 18,
    preset: str = "medium",
) -> tuple[str, list[dict]]:
    """Parse picks, snap, render each short to its own clip, write captions.

    Each short produces (in out_dir):
        short_NN_title.mp4   the cut clip at ORIGINAL resolution (time-trim only)
        short_NN_title.ass   the styled vertical caption file
    Reframing to 9:16 is left to the user. For audio-only sources the clip is wav.
    """
    picks = parse_shorts_markup(shorts_markup)
    if not picks:
        return ("# no SHORT lines found in the input\n", [])

    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    summary_lines = [f"# {len(picks)} short(s) written to {out_dir}"]

    for idx, p in enumerate(picks, start=1):
        rs = max(0.0, min(p["start"], duration_s))
        re = max(0.0, min(p["end"], duration_s))
        snap_s, snap_e, warns = snap_short(rs, re, segments, min_s, max_s)

        base = _safe_name(p["title"], idx)

        # caption file (times relative to the short's start)
        caption_path = ""
        if write_captions:
            ass_file = out_dir / (base + ".ass")
            within = [s for s in segments if _bounds(s)[1] > snap_s and _bounds(s)[0] < snap_e]
            ass_file.write_text(
                build_ass_text(within, snap_s, style, caption_mode), encoding="utf-8"
            )
            caption_path = str(ass_file.resolve())

        # the actual cut clip
        clip_path = ""
        if render_clips and source_path is not None:
            try:
                if has_video:
                    clip = out_dir / (base + ".mp4")
                    if cut_mode == "keyframe_snap":
                        cut_streamcopy(source_path, snap_s, snap_e, clip)
                    else:
                        cut_reencode(source_path, snap_s, snap_e, clip, encoder, crf, preset)
                else:
                    clip = out_dir / (base + ".wav")
                    cut_audio(source_path, snap_s, snap_e, clip)
                clip_path = str(clip.resolve())
            except Exception as e:
                warns = warns + [f"clip render failed: {e}"]

        dur = snap_e - snap_s
        records.append({
            "index": idx, "title": p["title"], "start": snap_s, "end": snap_e,
            "duration": dur, "clip": clip_path,
            "captions": caption_path, "warnings": warns,
        })
        wtxt = ("  ⚠ " + "; ".join(warns)) if warns else ""
        clipname = (base + (".mp4" if has_video else ".wav")) if clip_path else "(no clip)"
        capname = (base + ".ass") if caption_path else "(no captions)"
        summary_lines.append(
            f"{idx:02d}. {format_timecode(snap_s)} → {format_timecode(snap_e)}  "
            f"({dur:.1f}s)  {p['title']}{wtxt}\n     clip: {clipname}   captions: {capname}"
        )

    return ("\n".join(summary_lines) + "\n", records)

# ======================= render =======================
import logging
import uuid
from pathlib import Path
from typing import Optional


log = logging.getLogger("norfmare_video")


class RenderError(RuntimeError):
    pass


def _check_supported(timeline: Timeline) -> None:
    bad = [e for e in timeline.events if e.type not in V1_SUPPORTED]
    if bad:
        lines = ", ".join(f"{e.type.value}@line{e.source_line}" for e in bad)
        raise RenderError(
            f"unsupported event type(s) for v1 rendering: {lines}. "
            f"Supported: {', '.join(t.value for t in V1_SUPPORTED)}."
        )


def _subtract(spans: list[list[float]], rstart: float, rend: float) -> list[list[float]]:
    """Subtract [rstart, rend] from a sorted list of spans."""
    out: list[list[float]] = []
    for s, e in spans:
        if rend <= s or rstart >= e:
            out.append([s, e])  # no overlap
            continue
        if rstart > s:
            out.append([s, min(rstart, e)])
        if rend < e:
            out.append([max(rend, s), e])
    return [sp for sp in out if sp[1] - sp[0] > 1e-4]


def resolve_retained_ranges(timeline: Timeline) -> list[tuple[float, float]]:
    """Compute the ordered list of (start, end) ranges to render.

    Returns spans in output order. v1 REORDER support is intentionally simple:
    it reorders the resolved retained spans, not arbitrary frame ranges.
    """
    src = timeline.source
    keeps = timeline.events_of(EventType.KEEP)

    if keeps:
        # Preserve written order: the sequence of KEEP lines IS the playback
        # order. This is how reordering works — reorder the KEEP lines.
        spans = [[e.start_s, e.end_s] for e in keeps]
    else:
        spans = [[0.0, src.duration_s]]

    # Subtract removals (REMOVE ranges and CUT-implied splits are handled
    # as removals of zero-length is meaningless, so CUT alone keeps all and
    # only matters once paired with REMOVE; in v1 we treat REMOVE as the
    # removal mechanism).
    for ev in timeline.events_of(EventType.REMOVE):
        spans = _subtract(spans, ev.start_s, ev.end_s)

    # clamp to source bounds
    spans = [[max(0.0, s), min(src.duration_s, e)] for s, e in spans]
    spans = [sp for sp in spans if sp[1] - sp[0] > 1e-4]

    return [(s, e) for s, e in spans]


def render_timeline(
    timeline: Timeline,
    work_root: Path,
    cut_mode: str = "keyframe_snap",
    encoder: str = "libx264",
    crf: int = 18,
    preset: str = "medium",
) -> MediaSource:
    """Render the timeline to a file and return a MediaSource for the result.

    cut_mode:
        keyframe_snap  - stream-copy (fast, snaps cuts to keyframes)
        full_reencode  - re-encode every chunk (frame accurate, slow)
        hybrid         - re-encode only chunks whose start isn't on a keyframe
    """
    _check_supported(timeline)
    ranges = resolve_retained_ranges(timeline)
    if not ranges:
        raise RenderError("nothing left to render: all source ranges removed")

    run_id = uuid.uuid4().hex[:8]
    work = work_root / f"norfmare_video_{run_id}"
    work.mkdir(parents=True, exist_ok=True)
    src_path = timeline.source.path

    # Audio-only source: cut and concatenate audio, skip all frame work.
    if not timeline.source.has_video:
        return _render_audio(ranges, work, src_path)

    keyframes: Optional[list[float]] = None
    if cut_mode == "hybrid":
        keyframes = ff.probe_keyframes(src_path)

    zoom_events = timeline.events_of(EventType.ZOOM)
    w, h = timeline.source.width, timeline.source.height

    chunks: list[Path] = []
    for i, (start, end) in enumerate(ranges, start=1):
        out = work / f"chunk_{i:04d}.mp4"
        # collect zoom windows overlapping this retained span
        overlapping = [z for z in zoom_events if z.start_s < end and (z.end_s or z.start_s) > start]
        if overlapping:
            zooms_rel = []
            for z in overlapping:
                a = max(0.0, z.start_s - start)
                b = min(end, z.end_s) - start
                if b <= a:
                    continue
                try:
                    scale = float(z.args.get("scale", "1.2"))
                except ValueError:
                    scale = 1.2
                scale = max(1.0, min(4.0, scale))
                zooms_rel.append((a, b, scale))
            if zooms_rel:
                first = overlapping[0]
                try:
                    tx = float(first.args.get("target_x", "0.5"))
                    ty = float(first.args.get("target_y", "0.5"))
                except ValueError:
                    tx, ty = 0.5, 0.5
                vf = build_zoom_vf(w, h, zooms_rel, target_x=tx, target_y=ty)
                ff.cut_reencode(src_path, start, end, out, encoder, crf, preset, vf=vf)
                chunks.append(out)
                continue
        # no zoom on this chunk: normal path
        if cut_mode == "keyframe_snap":
            ff.cut_streamcopy(src_path, start, end, out)
        elif cut_mode == "full_reencode":
            ff.cut_reencode(src_path, start, end, out, encoder, crf, preset)
        elif cut_mode == "hybrid":
            _cut_hybrid(src_path, start, end, out, keyframes or [], encoder, crf, preset, work, i)
        else:
            raise RenderError(f"unknown cut_mode {cut_mode!r}")
        chunks.append(out)

    final = work / "final.mp4"
    ff.concat(chunks, final, work)

    meta = ff.probe(final)
    return _media_source_from_probe(final, meta)


def _cut_hybrid(src, start, end, out, keyframes, encoder, crf, preset, work, idx):
    """Re-encode the head up to the next keyframe, stream-copy the rest."""
    kf_after = next((k for k in keyframes if k >= start - 1e-3), None)
    on_keyframe = kf_after is not None and abs(kf_after - start) < (1.0 / 60.0)
    if on_keyframe or kf_after is None or kf_after >= end:
        ff.cut_reencode(src, start, end, out, encoder, crf, preset)
        return
    head = work / f"chunk_{idx:04d}_head.mp4"
    body = work / f"chunk_{idx:04d}_body.mp4"
    ff.cut_reencode(src, start, kf_after, head, encoder, crf, preset)
    ff.cut_streamcopy(src, kf_after, end, body)
    ff.concat([head, body], out, work)


def _media_source_from_probe(path: Path, meta: dict) -> MediaSource:
    vstream = next((s for s in meta["streams"] if s["codec_type"] == "video"), None)
    astream = next((s for s in meta["streams"] if s["codec_type"] == "audio"), None)
    duration = float(meta["format"].get("duration", 0.0))

    if vstream is None:
        if astream is None:
            raise RenderError(f"no audio or video stream in {path}")
        return MediaSource(
            path=path,
            duration_s=duration,
            fps=0.0,
            width=0,
            height=0,
            has_audio=True,
            video_codec="none",
            audio_codec=astream.get("codec_name"),
            has_video=False,
        )

    num, den = (vstream.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
    fps = float(num) / float(den) if float(den) else 0.0

    return MediaSource(
        path=path,
        duration_s=duration,
        fps=fps,
        width=int(vstream.get("width", 0)),
        height=int(vstream.get("height", 0)),
        has_audio=astream is not None,
        video_codec=vstream.get("codec_name", "unknown"),
        audio_codec=astream.get("codec_name") if astream else None,
        has_video=True,
    )


def _render_audio(ranges, work: Path, src_path: Path) -> MediaSource:
    """Cut and concatenate audio for an audio-only source. Ignores ZOOM etc."""
    chunks: list[Path] = []
    for i, (start, end) in enumerate(ranges, start=1):
        out = work / f"achunk_{i:04d}.wav"
        ff.cut_audio(src_path, start, end, out)
        chunks.append(out)
    final = work / "final.wav"
    ff.concat(chunks, final, work)
    return _media_source_from_probe(final, ff.probe(final))


def media_source_from_path(path: Path) -> MediaSource:
    """Public helper used by VideoLoader."""
    return _media_source_from_probe(path, ff.probe(path))

# ======================= censor =======================
import random


DEFAULT_CENSOR_WORDS = """# one entry per line — lowercase substring match
# (the report lists every hit, so overmatches are easy to spot and remove)
# norwegian
faen
jævl
helvete
satan
fitte
kuk
pikk
dritt
forbann
# english
fuck
shit
bitch
cunt
asshole
motherfuck
dick
bastard
whore
pussy
"""

_SFX_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus"}
_WORD_PUNCT = ".,!?;:…\"'`´«»()[]{}<>-–—*"


def parse_censor_wordlist(text: str) -> list[str]:
    """Wordlist widget text -> lowercase stems.

    One entry per line (commas also work). '#' starts a comment.
    """
    stems: list[str] = []
    for line in (text or "").splitlines():
        line = line.split("#", 1)[0]
        for tok in line.replace(",", " ").split():
            t = tok.strip().lower()
            if t and t not in stems:
                stems.append(t)
    return stems


def resolve_sfx_files(path: Path) -> list[Path]:
    """A file -> [that file]; a folder -> every audio file inside (sorted)."""
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in _SFX_EXTS
        )
        if not files:
            raise ValueError(
                f"no audio files ({', '.join(sorted(_SFX_EXTS))}) in folder: {path}"
            )
        return files
    raise ValueError(f"sfx path not found: {path}")


def _norm_word(w: str) -> str:
    return w.strip().strip(_WORD_PUNCT).lower()


def collect_censor_hits(segments: list, stems: list[str]) -> tuple[list[dict], bool]:
    """Scan a word-level transcript for stem matches.

    Returns (hits, saw_words). Each hit: {"start","end","word","stem"}.
    saw_words False means no segment carried word timestamps at all.
    """
    hits: list[dict] = []
    saw_words = False
    for seg in segments:
        words = seg.get("words") if isinstance(seg, dict) else None
        if not words:
            continue
        saw_words = True
        for w in words:
            try:
                ws, we = float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            norm = _norm_word(str(w.get("word", "")))
            if not norm or we <= ws:
                continue
            stem = next((s for s in stems if s in norm), None)
            if stem is not None:
                hits.append({"start": ws, "end": we, "word": norm, "stem": stem})
    hits.sort(key=lambda h: h["start"])
    return hits, saw_words


def _merge_censor_spans(hits: list[dict], pad_s: float, duration_s: float) -> list[dict]:
    """Pad each hit and merge overlapping/adjacent spans."""
    spans: list[dict] = []
    for h in hits:
        a = max(0.0, h["start"] - pad_s)
        b = min(duration_s, h["end"] + pad_s)
        if b <= a:
            continue
        if spans and a <= spans[-1]["end"] + 1e-3:
            spans[-1]["end"] = max(spans[-1]["end"], b)
            spans[-1]["words"].append(h["word"])
        else:
            spans.append({"start": a, "end": b, "words": [h["word"]]})
    return spans


def censor_words_render(
    source: MediaSource,
    segments: list,
    stems: list[str],
    sfx_files: list[Path],
    work_root: Path,
    *,
    sfx_volume: float = 0.9,
    duck_original: float = 0.0,
    pad_ms: int = 60,
    sfx_fit: str = "natural",
    seed: int = 0,
) -> tuple[MediaSource, str]:
    """Mute wordlist hits and overlay a sound effect on each.

    Video is stream-copied (untouched); only the audio is re-encoded. Nothing
    is cut, so duration and all timecodes are preserved. Returns
    (censored MediaSource, human-readable report). If nothing matches, the
    original source is returned unchanged.
    """
    hits, saw_words = collect_censor_hits(segments, stems)
    if not saw_words:
        raise ValueError(
            "the transcript has no word timestamps. Turn word_timestamps ON "
            "in the Transcribe Video node and queue again — the censor needs "
            "per-word timing to hit just the curse word."
        )
    if not hits:
        return source, "# censor: no wordlist matches — audio passed through unchanged"

    spans = _merge_censor_spans(hits, pad_ms / 1000.0, source.duration_s)
    rng = random.Random(seed)
    picks = [rng.choice(sfx_files) for _ in spans]

    run_id = uuid.uuid4().hex[:8]
    work = work_root / f"norfmare_censor_{run_id}"
    work.mkdir(parents=True, exist_ok=True)

    duck = max(0.0, min(1.0, float(duck_original)))
    vol = max(0.0, float(sfx_volume))
    fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"

    parts: list[str] = []
    main = [f"[0:a]{fmt}"]
    for sp in spans:
        main.append(
            f"volume=enable='between(t,{sp['start']:.3f},{sp['end']:.3f})':volume={duck:.3f}"
        )
    parts.append(",".join(main) + "[main]")

    for i, sp in enumerate(spans, start=1):
        chain = [f"[{i}:a]{fmt}", f"volume={vol:.3f}"]
        if sfx_fit == "trim_to_word":
            d = (sp["end"] - sp["start"]) + 0.20
            fade_at = max(0.0, d - 0.08)
            chain.append(f"atrim=0:{d:.3f}")
            chain.append(f"afade=t=out:st={fade_at:.3f}:d=0.08")
        delay_ms = int(round(sp["start"] * 1000))
        chain.append(f"adelay=delays={delay_ms}:all=1")
        parts.append(",".join(chain) + f"[s{i}]")

    mix_in = "[main]" + "".join(f"[s{i}]" for i in range(1, len(spans) + 1))
    parts.append(
        f"{mix_in}amix=inputs={len(spans) + 1}:duration=first:normalize=0[aout]"
    )

    script = work / "censor_filter.txt"
    script.write_text(";\n".join(parts) + "\n", encoding="utf-8")

    suf = source.path.suffix.lower()
    if not source.has_video:
        suf = ".wav"
    elif suf in {".webm", ""}:
        # webm can't carry aac; fall over to mkv which takes anything
        suf = ".mkv"
    out = work / ("censored" + suf)

    ffbin = _require_binary("ffmpeg")
    cmd = [ffbin, "-y", "-i", str(source.path)]
    for pick in picks:
        cmd += ["-i", str(pick)]
    cmd += ["-filter_complex_script", str(script)]
    if source.has_video:
        cmd += [
            "-map", "0:v:0", "-c:v", "copy",
            "-map", "[aout]", "-c:a", "aac", "-b:a", "256k",
            "-movflags", "+faststart",
        ]
    else:
        cmd += ["-map", "[aout]", "-c:a", "pcm_s16le"]
    cmd.append(str(out))
    _run(cmd)

    lines = [f"# censor: {len(hits)} word(s) muted in {len(spans)} span(s)"]
    for sp, pick in zip(spans, picks):
        lines.append(
            f"{format_timecode(sp['start'])}-{format_timecode(sp['end'])}  "
            + " ".join(sp["words"]) + f"  ->  {pick.name}"
        )
    report = "\n".join(lines)
    return _media_source_from_probe(out, probe(out)), report
