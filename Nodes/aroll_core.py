"""
norfmare_aroll.core
===================
Pure-Python core for the A-roll talking-head compositor.

NO torch / no ComfyUI imports live here on purpose: everything in this file can
be unit-tested from a plain `python3` shell. The ComfyUI node wrappers in
nodes.py are thin shells that call into these functions.

Coordinate convention
----------------------
All anchors are NORMALISED (0..1) relative to the final canvas, so they are
resolution-independent and survive re-rendering at any size:

    anchor = {"x": 0.50, "y": 0.62, "scale": 0.18, "angle": 0.0}

    x, y   : centre of the mouth, as a fraction of canvas width / height
    scale  : mouth WIDTH as a fraction of canvas width
    angle  : rotation in degrees (clockwise positive)

Data shapes
-----------
    rgba image  : np.float32 [H, W, 4], range 0..1
    rgb  image  : np.float32 [H, W, 3], range 0..1
    mouth cues  : [{"start": float, "end": float, "value": "A".."H"/"X"}, ...]
    pose lib    : {pose_id: {"rgba": np.ndarray[H,W,4], "anchor": {...}}}
    mouth set   : {"A": rgba, "B": rgba, ...}  (single shared anchor from pose)
    timeline    : [{"start": float, "end": float, "pose_id": str}, ...]
"""

import os
import json
import math
import glob
import wave
import shutil
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image

try:
    import cv2
    _HAS_CV2 = True
except Exception:          # pragma: no cover
    _HAS_CV2 = False


# ----------------------------------------------------------------------------
# Image IO
# ----------------------------------------------------------------------------
def load_rgba(path):
    """Load any image as float32 RGBA [H,W,4] in 0..1."""
    im = Image.open(path).convert("RGBA")
    return np.asarray(im, dtype=np.float32) / 255.0


def save_rgb(path, rgb):
    """Save float RGB [H,W,3] 0..1 as PNG/JPG depending on extension."""
    arr = np.clip(rgb, 0.0, 1.0)
    arr = (arr * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(path)


def fit_to_canvas(rgba, W, H, mode="contain"):
    """Resize an RGBA image to fit a WxH canvas, centred, transparent padding.

    mode='contain' -> whole image visible (letterboxed)
    mode='cover'   -> fills canvas, may crop
    """
    h, w = rgba.shape[:2]
    if (w, h) == (W, H):
        return rgba
    scale = (max(W / w, H / h) if mode == "cover" else min(W / w, H / h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = _resize(rgba, nw, nh)
    canvas = np.zeros((H, W, 4), dtype=np.float32)
    ox, oy = (W - nw) // 2, (H - nh) // 2
    _paste(canvas, resized, ox, oy)
    return canvas


def _resize(rgba, nw, nh):
    if _HAS_CV2:
        interp = cv2.INTER_AREA if (nw < rgba.shape[1]) else cv2.INTER_LINEAR
        return cv2.resize(rgba, (nw, nh), interpolation=interp).astype(np.float32)
    im = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
    return np.asarray(im.resize((nw, nh), Image.LANCZOS), dtype=np.float32) / 255.0


# ----------------------------------------------------------------------------
# Compositing
# ----------------------------------------------------------------------------
def _paste(dst_rgba, src_rgba, x, y):
    """Alpha-composite src over dst at top-left (x,y). Mutates dst. Clips."""
    H, W = dst_rgba.shape[:2]
    h, w = src_rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return dst_rgba
    sx0, sy0 = x0 - x, y0 - y
    src = src_rgba[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    dst = dst_rgba[y0:y1, x0:x1]
    sa = src[..., 3:4]
    da = dst[..., 3:4]
    out_a = sa + da * (1.0 - sa)
    safe = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (src[..., :3] * sa + dst[..., :3] * da * (1.0 - sa)) / safe
    dst[..., :3] = out_rgb
    dst[..., 3:4] = out_a
    return dst_rgba


def scale_rotate(rgba, scale, angle_deg):
    """Scale (uniform) then rotate an RGBA tile about its own centre."""
    h, w = rgba.shape[:2]
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = _resize(rgba, nw, nh)
    if abs(angle_deg) < 1e-3:
        return img
    if _HAS_CV2:
        # pad to a square big enough so rotation never clips the corners
        diag = int(math.ceil(math.hypot(nw, nh)))
        pad = np.zeros((diag, diag, 4), dtype=np.float32)
        ox, oy = (diag - nw) // 2, (diag - nh) // 2
        pad[oy:oy + nh, ox:ox + nw] = img
        M = cv2.getRotationMatrix2D((diag / 2, diag / 2), -angle_deg, 1.0)
        return cv2.warpAffine(pad, M, (diag, diag),
                              flags=cv2.INTER_LINEAR,
                              borderValue=(0, 0, 0, 0)).astype(np.float32)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA")
    im = im.rotate(angle_deg, expand=True, resample=Image.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def place_centered(canvas_rgba, tile_rgba, cx_px, cy_px):
    """Paste tile so its centre lands on (cx_px, cy_px)."""
    h, w = tile_rgba.shape[:2]
    _paste(canvas_rgba, tile_rgba, int(round(cx_px - w / 2)),
           int(round(cy_px - h / 2)))
    return canvas_rgba


def place_mouth(canvas_rgba, mouth_rgba, anchor, W, H):
    """Scale mouth to anchor.scale*W wide, rotate, centre on anchor (x,y)."""
    target_w = max(1.0, anchor["scale"] * W)
    s = target_w / mouth_rgba.shape[1]
    tile = scale_rotate(mouth_rgba, s, anchor.get("angle", 0.0))
    place_centered(canvas_rgba, tile, anchor["x"] * W, anchor["y"] * H)
    return canvas_rgba


def flatten(canvas_rgba, bg=(0.0, 0.0, 0.0)):
    """Composite RGBA over a solid background -> RGB float [H,W,3]."""
    a = canvas_rgba[..., 3:4]
    bg_arr = np.array(bg, dtype=np.float32).reshape(1, 1, 3)
    return canvas_rgba[..., :3] * a + bg_arr * (1.0 - a)


# ----------------------------------------------------------------------------
# Moving hold  (keeps a held still from feeling dead, with ZERO morph)
# ----------------------------------------------------------------------------
def _drift_components(t, p):
    """Continuous breathing/sway drift -> (rot_deg, zoom, tx_px, ty_px)."""
    if not p:
        return 0.0, 1.0, 0.0, 0.0
    two_pi = 2.0 * math.pi
    ty = p.get("breath_amp", 0.0) * math.sin(two_pi * p.get("breath_hz", 0.15) * t)
    tx = p.get("sway_amp", 0.0) * math.sin(two_pi * p.get("sway_hz", 0.08) * t)
    rot = p.get("rot_amp", 0.0) * math.sin(two_pi * p.get("rot_hz", 0.05) * t)
    zoom = p.get("zoom_base", 1.0) + p.get("zoom_amp", 0.0) * math.sin(
        two_pi * p.get("zoom_hz", 0.07) * t)
    return rot, zoom, tx, ty


def _wobble_components(t, cut_times, w):
    """Damped overshoot just after a pose change -> (d_rot, d_zoom, d_ty).

    A decaying sine that eases in from zero (sin(0)=0, so no pop on the cut),
    peaks fast, then settles - reads as the puppet 'landing' into the new pose.
    """
    if not w or not cut_times:
        return 0.0, 0.0, 0.0
    tau = None
    for c in cut_times:
        if c <= t:
            tau = t - c
        else:
            break
    if tau is None or tau > w.get("dur", 0.45):
        return 0.0, 0.0, 0.0
    env = math.exp(-w.get("decay", 9.0) * tau)
    s = math.sin(2.0 * math.pi * w.get("freq", 7.0) * tau)
    return (w.get("amp", 6.0) * env * s,
            w.get("zoom", 0.05) * env * s,
            w.get("shift", 8.0) * env * s)


def apply_frame_transform(rgb, t, hold_params=None, cut_times=None, wobble=None):
    """Single affine combining steady drift + pose-change wobble. Zero morph."""
    if not _HAS_CV2:
        return rgb
    H, W = rgb.shape[:2]
    rot, zoom, tx, ty = _drift_components(t, hold_params)
    wr, wz, wty = _wobble_components(t, cut_times, wobble)
    rot += wr
    zoom += wz
    ty += wty
    if (abs(ty) < 1e-3 and abs(tx) < 1e-3 and abs(rot) < 1e-3
            and abs(zoom - 1.0) < 1e-4):
        return rgb
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot, zoom)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT101).astype(np.float32)


def moving_hold(rgb, t, params):           # back-compat thin wrapper
    return apply_frame_transform(rgb, t, hold_params=params)


# ----------------------------------------------------------------------------
# Audio helpers  (no torchaudio / no librosa dependency)
# ----------------------------------------------------------------------------
def read_wav_mono(path):
    """Read a PCM .wav as float32 mono + sample rate. Std-lib only."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        sw_bytes = w.getsampwidth()
        raw = w.readframes(n)
    if sw_bytes == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw_bytes == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw_bytes == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError("Unsupported wav sample width: %d bytes" % sw_bytes)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def write_wav_mono(path, samples, sr):
    """Write float32 mono samples to 16-bit PCM wav. Std-lib only."""
    s = np.clip(samples, -1.0, 1.0)
    pcm = (s * 32767.0).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm)


def find_cut_times(samples, sr, silence_db=-34.0, min_silence=0.18,
                   win=0.03):
    """Return a list of cut times (seconds) at the CENTRE of each silent gap.

    These are natural pause points to swap poses on. Deterministic, no model.
    """
    if len(samples) == 0:
        return []
    hop = max(1, int(sr * win))
    n_win = max(1, len(samples) // hop)
    rms = np.empty(n_win, dtype=np.float32)
    for i in range(n_win):
        seg = samples[i * hop:(i + 1) * hop]
        rms[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
    peak = max(float(rms.max()), 1e-6)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6) / peak)
    silent = db < silence_db
    cuts = []
    i = 0
    while i < n_win:
        if silent[i]:
            j = i
            while j < n_win and silent[j]:
                j += 1
            dur = (j - i) * win
            if dur >= min_silence:
                centre = ((i + j) / 2.0) * win
                cuts.append(round(centre, 3))
            i = j
        else:
            i += 1
    return cuts


# ----------------------------------------------------------------------------
# Timeline construction  (the "no-LLM, smarter way" default)
# ----------------------------------------------------------------------------
def build_pose_timeline(duration, cut_times, pose_ids,
                        min_hold=1.2, max_hold=6.0, seed=0):
    """Turn pause points into a pose timeline, rotating poses without repeats.

    - cut only at provided pause points
    - merge segments shorter than min_hold
    - force an extra cut if a segment would exceed max_hold (variety)
    - never reuse the immediately-previous pose
    """
    if not pose_ids:
        raise ValueError("Need at least one pose_id")
    bounds = [0.0] + [c for c in cut_times if 0.0 < c < duration] + [float(duration)]
    bounds = sorted(set(round(b, 3) for b in bounds))

    # enforce max_hold by inserting synthetic cuts
    expanded = [bounds[0]]
    for b in bounds[1:]:
        prev = expanded[-1]
        gap = b - prev
        if gap > max_hold:
            n_extra = int(gap // max_hold)
            step = gap / (n_extra + 1)
            for k in range(1, n_extra + 1):
                expanded.append(round(prev + k * step, 3))
        expanded.append(b)
    bounds = expanded

    # build raw segments then merge short ones
    segs = [[bounds[i], bounds[i + 1]] for i in range(len(bounds) - 1)]
    merged = []
    for s in segs:
        if merged and (s[1] - merged[-1][0]) and (s[1] - s[0]) < min_hold and \
           (merged[-1][1] - merged[-1][0]) < max_hold:
            merged[-1][1] = s[1]
        else:
            merged.append(s)

    rng = np.random.default_rng(seed)
    out = []
    last = None
    for (a, b) in merged:
        choices = [p for p in pose_ids if p != last] or list(pose_ids)
        pick = choices[int(rng.integers(0, len(choices)))]
        out.append({"start": round(a, 3), "end": round(b, 3), "pose_id": pick})
        last = pick
    return out


def resolve_pose(timeline, t):
    for seg in timeline:
        if seg["start"] <= t < seg["end"]:
            return seg["pose_id"]
    return timeline[-1]["pose_id"] if timeline else None


def resolve_mouth(cues, t, rest="X"):
    for c in cues:
        if c["start"] <= t < c["end"]:
            return c["value"]
    return rest


# ----------------------------------------------------------------------------
# Anchor auto-detection
# ----------------------------------------------------------------------------
def detect_anchor_blob(rgba, dark_thresh=0.30, default=None):
    """Find a dark hole/blob on a light body (Dork Boy's mouth hole).

    Returns normalised anchor dict, or `default` if nothing found.
    Pure numpy + (optional) cv2 for connected components.
    """
    H, W = rgba.shape[:2]
    a = rgba[..., 3]
    lum = rgba[..., :3].mean(axis=2)
    mask = ((lum < dark_thresh) & (a > 0.5)).astype(np.uint8)
    if mask.sum() < 4:
        return default
    if _HAS_CV2:
        num, lbl, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        if num <= 1:
            return default
        # largest non-background component
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cx, cy = cent[idx]
        bw = stats[idx, cv2.CC_STAT_WIDTH]
    else:
        ys, xs = np.where(mask > 0)
        cx, cy = xs.mean(), ys.mean()
        bw = xs.max() - xs.min() + 1
    return {"x": float(cx / W), "y": float(cy / H),
            "scale": float(max(bw / W, 0.03)), "angle": 0.0}


def detect_anchor_face(rgba, default=None):
    """Mouth centre via mediapipe FaceMesh (optional dep). Falls back to default."""
    try:
        import mediapipe as mp
    except Exception:
        return default
    H, W = rgba.shape[:2]
    rgb = (np.clip(rgba[..., :3], 0, 1) * 255).astype(np.uint8)
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,
                                         max_num_faces=1) as fm:
        res = fm.process(rgb)
    if not res.multi_face_landmarks:
        return default
    lm = res.multi_face_landmarks[0].landmark
    # outer-lip landmark indices in the 468-point mesh
    left, right = lm[61], lm[291]
    top, bottom = lm[0], lm[17]
    cx = (left.x + right.x) / 2.0
    cy = (top.y + bottom.y) / 2.0
    width = abs(right.x - left.x)
    return {"x": float(cx), "y": float(cy),
            "scale": float(max(width * 1.2, 0.03)), "angle": 0.0}


# ----------------------------------------------------------------------------
# Rhubarb wrapper
# ----------------------------------------------------------------------------
def run_rhubarb(audio_path, binary="rhubarb", recognizer="phonetic",
                extended_shapes="GHX", dialog_text=None, timeout=600):
    """Drive the Rhubarb CLI and return mouth cues. Raises on failure.

    recognizer: 'phonetic' (language-independent, use for Norwegian) or
                'pocketSphinx' (English only, more accurate).
    """
    if shutil.which(binary) is None and not os.path.isfile(binary):
        raise FileNotFoundError(
            "Rhubarb binary not found: %r. Download from "
            "github.com/DanielSWolf/rhubarb-lip-sync and set the path." % binary)
    out_json = tempfile.mktemp(suffix=".json")
    cmd = [binary, "-f", "json", "-o", out_json, "-r", recognizer]
    if extended_shapes:
        cmd += ["--extendedShapes", extended_shapes]
    dialog_path = None
    if dialog_text:
        dialog_path = tempfile.mktemp(suffix=".txt")
        with open(dialog_path, "w", encoding="utf-8") as f:
            f.write(dialog_text)
        cmd += ["-d", dialog_path]
    cmd += [audio_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    finally:
        for p in (out_json, dialog_path):
            if p and os.path.exists(p):
                os.remove(p)
    return [{"start": float(c["start"]), "end": float(c["end"]),
             "value": str(c["value"])} for c in data.get("mouthCues", [])]


def load_cues_json(path):
    """Load mouth cues from a Rhubarb json file produced outside the node."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [{"start": float(c["start"]), "end": float(c["end"]),
             "value": str(c["value"])} for c in data.get("mouthCues", [])]


# ----------------------------------------------------------------------------
# The render itself  (a generator, so callers stream frames to disk)
# ----------------------------------------------------------------------------
def render_frames(pose_lib, mouth_set, timeline, cues, fps, W, H,
                  duration=None, bg=(0.0, 0.0, 0.0), rest_shape="X",
                  hold_params=None, blink=None, pose_fit="cover",
                  wobble=None):
    """Yield (frame_index, rgb_frame) tuples.

    wobble (optional): damped overshoot on each pose change. dict keys
        amp(deg) zoom shift(px) freq decay dur  -> see _wobble_components.
    blink (optional): {"rgba": closed-eyes rgba, "anchor": {x,y,scale,angle},
                       "interval": secs between blinks, "dur": blink length}
    """
    if duration is None:
        ends = [t["end"] for t in timeline] + [c["end"] for c in cues]
        duration = max(ends) if ends else 0.0
    total = int(math.ceil(duration * fps))

    # pose-change times drive both wobble and (in the node) the swish SFX
    cut_times = sorted(s["start"] for s in timeline if s["start"] > 1e-6)

    # pre-fit poses to canvas once (cache)
    fitted = {}
    for pid, p in pose_lib.items():
        fitted[pid] = fit_to_canvas(p["rgba"], W, H, mode=pose_fit)

    for i in range(total):
        t = i / fps
        pid = resolve_pose(timeline, t)
        if pid is None:
            continue
        canvas = fitted[pid].copy()
        anchor = pose_lib[pid].get("anchor")

        # blink overlay (closed eyes) on a steady schedule
        if blink and blink.get("rgba") is not None:
            iv = max(0.5, blink.get("interval", 4.0))
            bd = blink.get("dur", 0.12)
            phase = t % iv
            if phase < bd:
                place_mouth(canvas, blink["rgba"], blink["anchor"], W, H)

        # mouth swap
        if anchor is not None:
            shape = resolve_mouth(cues, t, rest=rest_shape)
            tile = mouth_set.get(shape)
            if tile is None:
                tile = mouth_set.get(rest_shape)
            if tile is not None:
                place_mouth(canvas, tile, anchor, W, H)

        rgb = flatten(canvas, bg=bg)
        rgb = apply_frame_transform(rgb, t, hold_params=hold_params,
                                    cut_times=cut_times, wobble=wobble)
        yield i, rgb


def synth_swish(sr, dur=0.18, seed=0):
    """Synthesize a short whoosh/swish: shaped noise with a fast attack/decay."""
    n = max(1, int(sr * dur))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    hp = np.diff(noise, prepend=noise[0])          # crude highpass -> 'shh'
    t = np.arange(n) / sr
    env = np.exp(-t / (dur * 0.35)) * (1.0 - np.exp(-t / 0.005))
    sig = hp * env
    peak = float(np.abs(sig).max())
    return (sig / peak * 0.9).astype(np.float32) if peak > 1e-6 else sig


def resample_linear(x, sr_in, sr_out):
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = max(1, int(round(len(x) * sr_out / sr_in)))
    xp = np.linspace(0.0, 1.0, len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def build_sfx_track(cut_times, swish, sr, duration, gain=0.6):
    """Place the swish at each pose-change time on a silent track."""
    track = np.zeros(int(sr * duration) + len(swish) + 1, dtype=np.float32)
    for c in cut_times:
        i = int(round(c * sr))
        j = min(len(track), i + len(swish))
        track[i:j] += swish[:j - i] * gain
    return track


def mix_tracks(voice, v_sr, sfx, sfx_sr):
    """Sum a voice track and an sfx track (resampling sfx to voice sr), clip."""
    sfx_r = resample_linear(sfx, sfx_sr, v_sr) if sfx is not None else None
    n = max(len(voice) if voice is not None else 0,
            len(sfx_r) if sfx_r is not None else 0)
    out = np.zeros(n, dtype=np.float32)
    if voice is not None:
        out[:len(voice)] += voice
    if sfx_r is not None:
        out[:len(sfx_r)] += sfx_r
    return np.clip(out, -1.0, 1.0)


def mux_ffmpeg(frames_dir, out_path, fps, audio_path=None,
               pattern="frame_%06d.png", crf=18, ffmpeg="ffmpeg"):
    """Assemble a PNG sequence (+ optional audio) into an mp4 via ffmpeg."""
    if shutil.which(ffmpeg) is None:
        raise FileNotFoundError("ffmpeg not found on PATH (%r)" % ffmpeg)
    cmd = [ffmpeg, "-y", "-framerate", str(fps),
           "-i", os.path.join(frames_dir, pattern)]
    if audio_path:
        cmd += ["-i", audio_path]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]
    if audio_path:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [out_path]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path
