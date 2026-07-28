"""
Beat Sync Speech v3 — norfmare_nodes
------------------------------------
One-click beat alignment for spoken-word / flat-delivery TTS.

v3 adds FLOW REFERENCE (optional):
  * Plug a scat/mumble recording into `flow_reference` and the TTS onsets
    are warped onto the scat's onset pattern — you perform the rhythm,
    the TTS carries the words. Mapping is syllable-to-syllable (onset i
    of the TTS lands where onset i of the scat lands), so scat the actual
    line's rhythm with a matching syllable count. Count mismatches are
    interpolated proportionally and flagged in the report.
  * `flow_quantize` (0-1): how much the scat onsets themselves get snapped
    toward the grid before use. 0 = raw human timing (default), 1 = fully
    quantized scat. The grid comes from `tempo_reference` if connected,
    else the bpm widget. Middle values give "tightened but human".
  * Priority: flow_reference connected -> flow mode (beat_anchor_ratio is
    ignored, mapping is 1:1). Not connected -> grid mode exactly as v2.
  * In flow mode the timeline is the SCAT's timeline: scat over the beat,
    and lay the synced output at t=0 of that same beat.

v2 fixes over v1:
  * DRIFT CORRECTION: the phase vocoder never returns exactly the requested
    length. v1 let those errors accumulate, so late onsets drifted far off
    grid. v2 recomputes every segment's target from the ACTUAL output
    length so far (feedback), and exact-fits small residuals.
  * SPEECH-TUNED ONSETS: pre-emphasis + median-aggregated onset envelope.
  * ADAPTIVE FFT: short segments are stretched instead of silently skipped.
  * DEBUG MIX OUTPUT: synced speech pre-mixed over the instrumental (or
    scat, or a click track) at guaranteed alignment — the truth-teller.

Alignment rule: targets are absolute times in the reference's timeline
(instrumental in grid mode, scat in flow mode). Place the synced file at
t=0 of that reference in your edit.

Dependency: librosa>=0.10.0
    python_embeded\\python.exe -m pip install librosa
"""

import numpy as np
import torch

try:
    import librosa
    _HAS_LIBROSA = True
except ImportError:
    _HAS_LIBROSA = False

SUBDIV_MAP = {"1/4": 1, "1/8": 2, "1/16": 4, "1/32": 8}


# ----------------------------------------------------------------------
# audio <-> ComfyUI AUDIO dict helpers
# ----------------------------------------------------------------------
def _audio_to_mono(audio):
    wf = audio["waveform"]
    sr = int(audio["sample_rate"])
    y = wf[0].float().mean(dim=0).cpu().numpy()
    return np.ascontiguousarray(y, dtype=np.float32), sr


def _mono_to_audio(y, sr):
    t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    return {"waveform": t.unsqueeze(0).unsqueeze(0), "sample_rate": int(sr)}


def _norm(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


# ----------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------
def _detect_onsets(y, sr):
    """Speech-tuned onset detection. Returns (times, frames, stress)."""
    y_pe = librosa.effects.preemphasis(y)
    onset_env = librosa.onset.onset_strength(
        y=y_pe, sr=sr, aggregate=np.median)
    frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, backtrack=True,
        delta=0.04, wait=2)
    if len(frames) == 0:
        return np.array([]), np.array([], dtype=int), np.array([])

    times = librosa.frames_to_time(frames, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    look = 8
    strength = np.array([
        onset_env[f:min(f + look, len(onset_env))].max()
        if f < len(onset_env) else 0.0 for f in frames])
    energy = np.array([
        rms[f:min(f + look, len(rms))].mean()
        if f < len(rms) else 0.0 for f in frames])
    stress = 0.5 * _norm(strength) + 0.5 * _norm(energy)
    return times, frames, stress


def _grids_from_bpm(bpm, offset, duration, subdiv):
    beat = 60.0 / max(bpm, 1e-3)
    fine_step = beat / subdiv
    coarse = np.arange(offset, duration + beat, beat)
    fine = np.arange(offset, duration + fine_step, fine_step)
    return coarse, fine, beat


def _grids_from_beats(beats, offset, duration, subdiv):
    beats = np.asarray(beats, dtype=np.float64) + offset
    if len(beats) < 2:
        return beats, beats, 0.5
    fine = []
    for i in range(len(beats) - 1):
        a, b = beats[i], beats[i + 1]
        for k in range(subdiv):
            fine.append(a + (b - a) * k / subdiv)
    fine.append(beats[-1])
    last_step = (beats[-1] - beats[-2]) / subdiv
    t = beats[-1] + last_step
    while t < duration:
        fine.append(t)
        t += last_step
    beat = float(np.median(np.diff(beats)))
    return beats, np.array(fine), beat


def _snap(onset_times, stress, coarse, fine, beat_anchor_ratio,
          strength, min_gap):
    """Grid mode: strong onsets -> beat grid, weak -> subdivision grid."""
    n = len(onset_times)
    if n == 0:
        return onset_times, np.zeros(0, dtype=bool), 0

    k = int(round(beat_anchor_ratio * n))
    strong = np.zeros(n, dtype=bool)
    if k > 0:
        strong[np.argsort(stress)[-k:]] = True

    targets = np.zeros(n)
    last = -1e9
    clamped = 0
    for i in range(n):
        grid = coarse if strong[i] else fine
        valid = grid[grid > last + min_gap]
        if len(valid) == 0:
            tgt = onset_times[i]
        else:
            nearest = valid[np.argmin(np.abs(valid - onset_times[i]))]
            tgt = onset_times[i] + strength * (nearest - onset_times[i])
        if tgt < last + min_gap:
            tgt = last + min_gap
            clamped += 1
        targets[i] = tgt
        last = tgt
    return targets, strong, clamped


def _map_flow(tts_onsets, flow_onsets):
    """Map TTS onsets onto scat onsets. 1:1 when counts match; otherwise
    proportional fractional-index interpolation (monotonic).
    Returns (raw_targets, mismatched)."""
    n, m = len(tts_onsets), len(flow_onsets)
    if n == m:
        return np.asarray(flow_onsets, dtype=np.float64).copy(), False
    fi = np.linspace(0.0, m - 1.0, n)
    return np.interp(fi, np.arange(m, dtype=np.float64),
                     np.asarray(flow_onsets, dtype=np.float64)), True


def _flow_targets(onset_times, flow_onsets, fine, flow_quantize,
                  strength, min_gap):
    """Flow mode: targets come from the scat's onset pattern, optionally
    quantized toward the grid, blended by strength, monotonic-clamped."""
    raw, mismatched = _map_flow(onset_times, flow_onsets)
    n = len(onset_times)
    targets = np.zeros(n)
    last = -1e9
    clamped = 0
    for i in range(n):
        r = raw[i]
        if flow_quantize > 0.0 and len(fine) > 0:
            nearest = fine[np.argmin(np.abs(fine - r))]
            r = r + flow_quantize * (nearest - r)
        tgt = onset_times[i] + strength * (r - onset_times[i])
        if tgt < last + min_gap:
            tgt = last + min_gap
            clamped += 1
        targets[i] = tgt
        last = tgt
    return targets, clamped, mismatched


# ----------------------------------------------------------------------
# drift-corrected warping
# ----------------------------------------------------------------------
def _stretch_seg(seg, rate):
    """Phase-vocoder stretch with adaptive n_fft so short segments
    actually get processed."""
    n = len(seg)
    if n < 256 or abs(rate - 1.0) < 1e-3:
        return seg
    n_fft = int(min(2048, 2 ** np.floor(np.log2(max(n // 4, 256)))))
    try:
        return librosa.effects.time_stretch(
            y=seg, rate=float(rate), n_fft=n_fft,
            hop_length=n_fft // 4)
    except Exception:
        return seg


_EXACT_FIT_MS = 25.0


def _fit_length(piece, want, sr):
    """Trim or edge-pad small residuals so the boundary lands exactly."""
    diff = len(piece) - want
    max_fix = int(_EXACT_FIT_MS / 1000.0 * sr)
    if diff == 0 or abs(diff) > max_fix or want <= 0:
        return piece
    if diff > 0:
        return piece[:want]
    return np.pad(piece, (0, -diff), mode="edge")


def _warp(y, sr, onset_times, targets, max_stretch):
    """Stretch each inter-onset segment so onsets land on target times.
    Feedback per segment: rate is computed from the ACTUAL output length
    so far, so phase-vocoder length errors cannot accumulate."""
    onset_s = np.clip((onset_times * sr).astype(int), 0, len(y))
    target_s = np.round(targets * sr).astype(int)

    pieces = []
    out_len = 0
    rates = []
    land_err = []

    # head — everything before the first onset. May legitimately need
    # silence padding (e.g. the flow reference starts later than the TTS
    # does), so after a bounded stretch we pad/trim at the FRONT to land
    # the first onset exactly.
    head = y[:onset_s[0]]
    want = int(target_s[0])
    if want > 0:
        if len(head) > 0:
            rate = float(np.clip(len(head) / want,
                                 1.0 / max_stretch, max_stretch))
            piece = _stretch_seg(head, rate)
        else:
            piece = np.zeros(0, dtype=np.float32)
        if len(piece) < want:
            piece = np.pad(piece, (want - len(piece), 0), mode="constant")
        elif len(piece) > want:
            piece = piece[len(piece) - want:]
    else:
        piece = head[:0] if want == 0 else head
    pieces.append(piece)
    out_len += len(piece)
    land_err.append(abs(out_len - target_s[0]))

    # body — each segment aims for its absolute target boundary
    for i in range(len(onset_s) - 1):
        seg = y[onset_s[i]:onset_s[i + 1]]
        want = int(target_s[i + 1]) - out_len          # drift-corrected
        if len(seg) == 0 or want <= 0:
            pieces.append(seg)
            out_len += len(seg)
            continue
        rate = float(np.clip(len(seg) / want,
                             1.0 / max_stretch, max_stretch))
        rates.append(rate)
        piece = _fit_length(_stretch_seg(seg, rate), want, sr)
        pieces.append(piece)
        out_len += len(piece)
        land_err.append(abs(out_len - target_s[i + 1]))

    pieces.append(y[onset_s[-1]:])  # tail unconstrained
    out = np.concatenate(pieces) if pieces else y
    return out.astype(np.float32), rates, land_err


# ----------------------------------------------------------------------
# debug mix
# ----------------------------------------------------------------------
def _click_track(times, n_samples, sr):
    y = np.zeros(n_samples, dtype=np.float32)
    n = int(0.02 * sr)
    env = np.exp(-np.linspace(0.0, 8.0, n)).astype(np.float32)
    burst = (0.6 * np.sin(2 * np.pi * 1500.0 * np.arange(n) / sr)
             ).astype(np.float32) * env
    for t in times:
        s = int(t * sr)
        if 0 <= s and s + n <= n_samples:
            y[s:s + n] += burst
    return y


def _mix(a, b, gain_b=0.5):
    n = max(len(a), len(b))
    out = np.zeros(n, dtype=np.float32)
    out[:len(a)] += a
    out[:len(b)] += gain_b * b
    peak = np.abs(out).max()
    if peak > 1.0:
        out /= peak
    return out


# ----------------------------------------------------------------------
# the node
# ----------------------------------------------------------------------
class NorfmareBeatSyncSpeech:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "speech": ("AUDIO",),
                "bpm": ("FLOAT", {"default": 120.0, "min": 40.0,
                                  "max": 300.0, "step": 0.1}),
                "subdivision": (list(SUBDIV_MAP.keys()), {"default": "1/8"}),
                "strength": ("FLOAT", {"default": 0.85, "min": 0.0,
                                       "max": 1.0, "step": 0.01}),
                "beat_anchor_ratio": ("FLOAT", {"default": 0.4, "min": 0.0,
                                                "max": 1.0, "step": 0.05}),
                "max_stretch": ("FLOAT", {"default": 1.6, "min": 1.1,
                                          "max": 4.0, "step": 0.1}),
                "grid_offset": ("FLOAT", {"default": 0.0, "min": -2.0,
                                          "max": 2.0, "step": 0.01}),
                # v3: how much the scat's own timing gets quantized toward
                # the grid before use (flow mode only). 0 = raw human feel.
                "flow_quantize": ("FLOAT", {"default": 0.0, "min": 0.0,
                                            "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "tempo_reference": ("AUDIO",),
                # v3: scat/mumble performance that defines the flow
                "flow_reference": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIO", "STRING")
    RETURN_NAMES = ("synced_speech", "debug_mix", "report")
    FUNCTION = "sync"
    CATEGORY = "norfmare/audio"

    def sync(self, speech, bpm, subdivision, strength, beat_anchor_ratio,
             max_stretch, grid_offset, flow_quantize,
             tempo_reference=None, flow_reference=None):
        if not _HAS_LIBROSA:
            raise RuntimeError(
                "Beat Sync Speech needs librosa. From the ComfyUI portable "
                "root run:  python_embeded\\python.exe -m pip install librosa"
            )

        y, sr = _audio_to_mono(speech)
        duration = len(y) / sr
        subdiv = SUBDIV_MAP[subdivision]

        onset_times, _, stress = _detect_onsets(y, sr)
        if len(onset_times) < 2:
            return (speech, speech,
                    "No usable onsets detected — returned original audio.")

        # --- optional references -------------------------------------
        ref = None
        flow = None
        flow_onsets = np.array([])

        if tempo_reference is not None:
            ref, ref_sr = _audio_to_mono(tempo_reference)
            if ref_sr != sr:
                ref = librosa.resample(ref, orig_sr=ref_sr, target_sr=sr)

        if flow_reference is not None:
            flow, flow_sr = _audio_to_mono(flow_reference)
            if flow_sr != sr:
                flow = librosa.resample(flow, orig_sr=flow_sr, target_sr=sr)
            flow_onsets, _, _ = _detect_onsets(flow, sr)

        # --- grid ------------------------------------------------------
        span = duration
        if ref is not None:
            span = max(span, len(ref) / sr)
        if flow is not None:
            span = max(span, len(flow) / sr)

        if ref is not None:
            tempo, beats = librosa.beat.beat_track(y=ref, sr=sr,
                                                   units="time")
            eff_bpm = float(np.atleast_1d(tempo)[0])
            coarse, fine, beat = _grids_from_beats(
                beats, grid_offset, span, subdiv)
            tempo_src = f"detected from instrumental ({eff_bpm:.1f} BPM)"
        else:
            coarse, fine, beat = _grids_from_bpm(
                bpm, grid_offset, span, subdiv)
            tempo_src = f"BPM widget ({bpm:.1f})"

        min_gap = max(0.03, beat / 16.0)

        # --- targets: flow mode or grid mode ---------------------------
        flow_mode = flow is not None and len(flow_onsets) >= 2
        mismatched = False
        if flow_mode:
            targets, clamped, mismatched = _flow_targets(
                onset_times, flow_onsets, fine, flow_quantize,
                strength, min_gap)
            strong = np.zeros(len(onset_times), dtype=bool)
        else:
            targets, strong, clamped = _snap(
                onset_times, stress, coarse, fine,
                beat_anchor_ratio, strength, min_gap)

        out, rates, land_err = _warp(y, sr, onset_times, targets,
                                     max_stretch)

        # --- debug mix: instrumental > scat > click track --------------
        if ref is not None:
            dbg = _mix(out, ref, gain_b=0.5)
        elif flow is not None:
            dbg = _mix(out, flow, gain_b=0.5)
        else:
            clicks = _click_track(coarse,
                                  max(len(out), int(span * sr)), sr)
            dbg = _mix(out, clicks, gain_b=1.0)

        # --- report -----------------------------------------------------
        rates_a = np.array(rates) if rates else np.array([1.0])
        err_ms = (np.array(land_err) / sr * 1000.0) if land_err else \
            np.array([0.0])
        n_clip = int((rates_a >= max_stretch - 1e-6).sum() +
                     (rates_a <= 1.0 / max_stretch + 1e-6).sum())

        lines = ["Beat Sync Speech v3"]
        if flow_mode:
            lines.append("  mode             : flow-guided (scat reference)")
            lines.append(
                f"  flow onsets      : {len(flow_onsets)}  |  "
                f"tts onsets {len(onset_times)}"
                + ("  <- MISMATCH: interpolated proportionally; re-scat "
                   "with matching syllable count for exact 1:1"
                   if mismatched else "  (1:1 mapping)"))
            lines.append(
                f"  flow_quantize    : {flow_quantize:.2f}"
                + ("  (grid: " + tempo_src + ")" if flow_quantize > 0
                   else "  (raw scat timing)"))
            if strength < 0.99:
                lines.append(
                    f"  note             : strength {strength:.2f} < 1.0 "
                    f"transfers the flow only partially — use 1.0 for "
                    f"full transfer")
        else:
            lines.append("  mode             : grid")
            lines.append(f"  tempo source     : {tempo_src}")
            lines.append(
                f"  beat-anchored    : {int(strong.sum())} "
                f"(ratio {beat_anchor_ratio:.2f})")
        lines.append(
            f"  subdivision      : {subdivision}  | strength "
            f"{strength:.2f}  | offset {grid_offset:+.2f}s")
        lines.append(
            f"  onsets detected  : {len(onset_times)}"
            f"  (sanity: roughly 1 per syllable expected)")
        lines.append(f"  monotonic clamps : {clamped}")
        lines.append(
            f"  rate-limited segs: {n_clip} of {len(rates_a)}"
            + ("  <- raise max_stretch, or scat closer to the TTS pace"
               if n_clip > len(rates_a) // 3 else ""))
        lines.append(
            f"  stretch rate     : mean {rates_a.mean():.3f}  "
            f"min {rates_a.min():.3f}  max {rates_a.max():.3f}")
        lines.append(
            f"  landing error    : mean {err_ms.mean():.1f}ms  "
            f"max {err_ms.max():.1f}ms  (drift-corrected)")
        lines.append(
            f"  duration         : {duration:.2f}s -> {len(out)/sr:.2f}s")
        lines.append(
            "  layup rule       : place synced file at t=0 of the "
            + ("scat's timeline (scat over the beat!)" if flow_mode
               else "instrumental"))
        report = "\n".join(lines)

        return (_mono_to_audio(out, sr), _mono_to_audio(dbg, sr), report)


NODE_CLASS_MAPPINGS = {"NorfmareBeatSyncSpeech": NorfmareBeatSyncSpeech}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NorfmareBeatSyncSpeech": "Beat Sync Speech (Norfmare)"
}
