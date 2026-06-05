"""
Beat Sync Speech — norfmare_nodes
---------------------------------
One-click beat alignment for spoken-word / flat-delivery TTS.

Pipeline:
  1. Detect syllable onsets in the speech (librosa onset detection, backtracked
     to the energy minimum so each onset sits at the true syllable start).
  2. Score each onset for "stress" (onset strength + local RMS energy).
  3. Build a tempo grid — either from a BPM widget, or detected from an
     optional instrumental plugged into `tempo_reference`.
  4. Snap STRONG onsets to the beat grid (1/4 notes) and WEAK onsets to the
     fine subdivision grid. This keeps emphasis on the beat and lets filler
     syllables float between — avoids the "metronome reading a phone book"
     problem that hard-snapping every onset causes with flat delivery.
  5. Non-uniform time-stretch each inter-onset segment so onsets land on
     their targets (librosa phase vocoder, per-segment).

Outputs the synced AUDIO plus a STRING sync report for debugging.

Dependency: librosa. From the ComfyUI portable root:
    python_embeded\\python.exe -m pip install librosa

Note: processes mono. TTS speech is virtually always mono; if a stereo clip
comes in it is downmixed before processing.
"""

import numpy as np
import torch

try:
    import librosa
    _HAS_LIBROSA = True
except ImportError:
    _HAS_LIBROSA = False

# subdivisions PER BEAT (the beat = a 1/4 note)
SUBDIV_MAP = {"1/4": 1, "1/8": 2, "1/16": 4, "1/32": 8}


# ----------------------------------------------------------------------
# audio <-> ComfyUI AUDIO dict helpers
# ----------------------------------------------------------------------
def _audio_to_mono(audio):
    """ComfyUI AUDIO dict -> (mono float32 ndarray, sample_rate)."""
    wf = audio["waveform"]                       # [B, C, N] torch tensor
    sr = int(audio["sample_rate"])
    y = wf[0].float().mean(dim=0).cpu().numpy()  # downmix to mono
    return np.ascontiguousarray(y, dtype=np.float32), sr


def _mono_to_audio(y, sr):
    """mono ndarray -> ComfyUI AUDIO dict [1, 1, N]."""
    t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    return {"waveform": t.unsqueeze(0).unsqueeze(0), "sample_rate": int(sr)}


def _norm(x):
    """Min-max normalize to 0..1; flat input -> zeros."""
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
    """Return (onset_times, onset_frames, stress_scores)."""
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    frames = librosa.onset.onset_detect(
        y=y, sr=sr, backtrack=True, onset_envelope=onset_env
    )
    if len(frames) == 0:
        return np.array([]), np.array([], dtype=int), np.array([])

    times = librosa.frames_to_time(frames, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    look = 8  # frames forward — strength peak sits just after a backtracked onset

    strength = np.array([
        onset_env[f:min(f + look, len(onset_env))].max()
        if f < len(onset_env) else 0.0
        for f in frames
    ])
    energy = np.array([
        rms[f:min(f + look, len(rms))].mean()
        if f < len(rms) else 0.0
        for f in frames
    ])
    # combined stress score: half spectral onset strength, half loudness
    stress = 0.5 * _norm(strength) + 0.5 * _norm(energy)
    return times, frames, stress


def _grids_from_bpm(bpm, offset, duration, subdiv):
    beat = 60.0 / max(bpm, 1e-3)
    fine_step = beat / subdiv
    coarse = np.arange(offset, duration + beat, beat)
    fine = np.arange(offset, duration + fine_step, fine_step)
    return coarse, fine, beat


def _grids_from_beats(beats, duration, subdiv):
    """Coarse grid = detected beats; fine grid interpolates between them."""
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 2:
        return beats, beats, 0.5
    fine = []
    for i in range(len(beats) - 1):
        a, b = beats[i], beats[i + 1]
        for k in range(subdiv):
            fine.append(a + (b - a) * k / subdiv)
    fine.append(beats[-1])
    # extrapolate the fine grid past the last detected beat
    last_step = (beats[-1] - beats[-2]) / subdiv
    t = beats[-1] + last_step
    while t < duration:
        fine.append(t)
        t += last_step
    beat = float(np.median(np.diff(beats)))
    return beats, np.array(fine), beat


def _snap(onset_times, stress, coarse, fine, beat_anchor_ratio,
          strength, min_gap):
    """Map each onset to a grid target. Strong onsets -> coarse beat grid,
    weak onsets -> fine subdivision grid. Monotonicity enforced."""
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
        if tgt < last + min_gap:        # keep segments strictly positive
            tgt = last + min_gap
            clamped += 1
        targets[i] = tgt
        last = tgt
    return targets, strong, clamped


def _stretch(seg, rate, n_fft=2048):
    """Phase-vocoder time-stretch one segment. rate>1 shortens, <1 lengthens."""
    if len(seg) < n_fft or abs(rate - 1.0) < 1e-3:
        return seg
    try:
        return librosa.effects.time_stretch(y=seg, rate=float(rate))
    except Exception:
        return seg  # never let one bad segment kill the whole render


def _warp(y, sr, onset_times, targets, max_stretch):
    """Stretch each inter-onset segment so onsets land on their targets."""
    onset_s = np.clip((onset_times * sr).astype(int), 0, len(y))
    orig_iv = np.diff(onset_times)
    tgt_iv = np.diff(targets)

    pieces = []
    rates = []

    # head — audio before the first onset, stretched to land first onset on grid
    head = y[:onset_s[0]]
    if onset_times[0] > 1e-3 and targets[0] > 1e-3:
        pieces.append(_stretch(head, onset_times[0] / targets[0]))
    else:
        pieces.append(head)

    # body
    for i in range(len(onset_s) - 1):
        seg = y[onset_s[i]:onset_s[i + 1]]
        od, td = orig_iv[i], tgt_iv[i]
        if od <= 1e-4 or td <= 1e-4:
            pieces.append(seg)
            continue
        rate = float(np.clip(od / td, 1.0 / max_stretch, max_stretch))
        rates.append(rate)
        pieces.append(_stretch(seg, rate))

    # tail — left unconstrained, kept as-is
    pieces.append(y[onset_s[-1]:])

    out = np.concatenate(pieces) if pieces else y
    return out.astype(np.float32), rates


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
            },
            "optional": {
                # plug in an instrumental to detect tempo + beat grid from it;
                # when connected this overrides the bpm widget
                "tempo_reference": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("synced_speech", "report")
    FUNCTION = "sync"
    CATEGORY = "norfmare/audio"

    def sync(self, speech, bpm, subdivision, strength, beat_anchor_ratio,
             max_stretch, grid_offset, tempo_reference=None):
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
            return (speech, "No usable onsets detected — returned original "
                            "audio unchanged.")

        # build the grid
        if tempo_reference is not None:
            ref, ref_sr = _audio_to_mono(tempo_reference)
            tempo, beats = librosa.beat.beat_track(
                y=ref, sr=ref_sr, units="time")
            eff_bpm = float(np.atleast_1d(tempo)[0])
            coarse, fine, beat = _grids_from_beats(beats, duration, subdiv)
            tempo_src = f"detected from instrumental ({eff_bpm:.1f} BPM)"
        else:
            eff_bpm = bpm
            coarse, fine, beat = _grids_from_bpm(
                bpm, grid_offset, duration, subdiv)
            tempo_src = f"BPM widget ({bpm:.1f})"

        min_gap = max(0.03, beat / 16.0)  # smallest allowed segment
        targets, strong, clamped = _snap(
            onset_times, stress, coarse, fine,
            beat_anchor_ratio, strength, min_gap)

        out, rates = _warp(y, sr, onset_times, targets, max_stretch)

        rates = np.array(rates) if rates else np.array([1.0])
        report = (
            f"Beat Sync Speech\n"
            f"  tempo source     : {tempo_src}\n"
            f"  subdivision      : {subdivision}  | strength {strength:.2f}\n"
            f"  onsets detected  : {len(onset_times)}\n"
            f"  beat-anchored    : {int(strong.sum())} "
            f"(ratio {beat_anchor_ratio:.2f})\n"
            f"  fine-grid onsets : {int((~strong).sum())}\n"
            f"  monotonic clamps : {clamped}"
            f"{'  <- raise subdivision or lower BPM if high' if clamped > len(onset_times)//4 else ''}\n"
            f"  stretch rate     : mean {rates.mean():.3f}  "
            f"min {rates.min():.3f}  max {rates.max():.3f}\n"
            f"  duration         : {duration:.2f}s -> {len(out)/sr:.2f}s"
        )
        return (_mono_to_audio(out, sr), report)


NODE_CLASS_MAPPINGS = {"NorfmareBeatSyncSpeech": NorfmareBeatSyncSpeech}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NorfmareBeatSyncSpeech": "Beat Sync Speech (Norfmare)"
}
