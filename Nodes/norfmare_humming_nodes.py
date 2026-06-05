"""
Norfmare Humming Nodes
======================
Reliable humming -> MIDI -> audio-render pipeline for ComfyUI.

Uses ONLY librosa + pretty_midi for pitch tracking and MIDI handling.
Optional fluidsynth for realistic instrument timbres.

Components:
- NorfmareHummingToTone:  audio in -> MIDI file + MIDI data object + synth audio
- NorfmareAudioAnalysis:  audio in -> BPM, key, key_confidence

MIDI output convention:
This node provides TWO MIDI outputs for maximum interop:

1. "midi_file" — a mido.MidiFile object. This is the de-facto standard MIDI
   type in ComfyUI (used by ComfyUI_RyanOnTheInside and most other MIDI node
   packs). Has the .tracks attribute that downstream nodes expect. Connect
   this to nodes like RyanOnTheInside's MIDIToAudio.

2. "midi" — a richer norfmare-style dict carrying the pretty_midi object plus
   pre-parsed notes and metadata:
        {
            "pretty_midi":      pretty_midi.PrettyMIDI object (live, manipulable),
            "midi_path":        str, absolute path to the saved .mid file,
            "notes": [
                {"pitch": int (0-127), "start": float (s), "end": float,
                 "velocity": int (0-127)},
                ...
            ],
            "tempo":            float, BPM as written into the MIDI file,
            "duration":         float, total duration in seconds,
            "note_count":       int,
        }
   Future norfmare nodes can consume this for advanced manipulation.

Dependencies (already in any modern ComfyUI install):
- librosa, pretty_midi, numpy, soundfile, torch
- mido (already a transitive dependency of pretty_midi)

Optional:
- pyfluidsynth  (only if you select synth_type='fluidsynth_piano')
"""

import os
from typing import List, Tuple

import numpy as np
import torch


# -- Lazy imports --------------------------------------------------------------

_LIBROSA = None
_PRETTY_MIDI = None
_MIDO = None


def _get_librosa():
    global _LIBROSA
    if _LIBROSA is None:
        import librosa
        _LIBROSA = librosa
    return _LIBROSA


def _get_pretty_midi():
    global _PRETTY_MIDI
    if _PRETTY_MIDI is None:
        import pretty_midi
        _PRETTY_MIDI = pretty_midi
    return _PRETTY_MIDI


def _get_mido():
    global _MIDO
    if _MIDO is None:
        import mido
        _MIDO = mido
    return _MIDO


# -- Audio I/O helpers ---------------------------------------------------------

def _comfy_audio_to_mono_numpy(audio_dict) -> np.ndarray:
    waveform = audio_dict["waveform"]
    if hasattr(waveform, "cpu"):
        waveform = waveform.cpu().numpy()
    waveform = np.asarray(waveform)
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=0)
    return waveform.astype(np.float32)


def _comfy_audio_to_mono_with_sr(audio_dict) -> Tuple[np.ndarray, int]:
    return _comfy_audio_to_mono_numpy(audio_dict), int(audio_dict["sample_rate"])


def _numpy_to_comfy_audio(samples: np.ndarray, sample_rate: int) -> dict:
    if samples.ndim == 1:
        samples = samples[np.newaxis, :]
    tensor = torch.from_numpy(samples.astype(np.float32))
    tensor = tensor.unsqueeze(0)
    return {"waveform": tensor, "sample_rate": int(sample_rate)}


# -- Key detection (Krumhansl-Schmuckler profiles) -----------------------------

_KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _detect_key(chroma: np.ndarray) -> Tuple[str, float]:
    if chroma.sum() <= 0:
        return "Unknown", 0.0
    chroma = chroma / chroma.sum()

    correlations = []
    for root in range(12):
        for profile, mode in [(_KS_MAJOR, "major"), (_KS_MINOR, "minor")]:
            rotated = np.roll(profile, root)
            rotated = rotated / rotated.sum()
            corr = np.corrcoef(chroma, rotated)[0, 1]
            correlations.append((corr, root, mode))

    correlations.sort(reverse=True)
    top_corr, top_root, top_mode = correlations[0]
    second_corr = correlations[1][0]
    confidence = max(0.0, min(1.0, (top_corr - second_corr) * 5 + top_corr))

    name = _KEY_NAMES[top_root]
    name = name + (" minor" if top_mode == "minor" else " major")
    return name, float(confidence)


# -- pYIN -> note events -------------------------------------------------------

def _extract_notes(
    mono: np.ndarray, sr: int, fmin_hz: float, fmax_hz: float,
    min_note_duration_s: float, pitch_smoothing_frames: int,
) -> List[Tuple[int, float, float]]:
    """Returns list of (midi_pitch, start_s, end_s)."""
    librosa = _get_librosa()

    f0, voiced_flag, _ = librosa.pyin(mono, fmin=fmin_hz, fmax=fmax_hz, sr=sr)
    times = librosa.times_like(f0, sr=sr)

    with np.errstate(invalid="ignore", divide="ignore"):
        midi_cont = librosa.hz_to_midi(f0)
    midi_cont = np.where(voiced_flag & ~np.isnan(midi_cont), midi_cont, np.nan)
    midi_rounded = np.round(midi_cont)

    if pitch_smoothing_frames > 1:
        smoothed = midi_rounded.copy()
        half = pitch_smoothing_frames // 2
        for i in range(len(midi_rounded)):
            lo = max(0, i - half)
            hi = min(len(midi_rounded), i + half + 1)
            window = midi_rounded[lo:hi]
            window = window[~np.isnan(window)]
            if len(window) > 0:
                vals, counts = np.unique(window, return_counts=True)
                smoothed[i] = vals[np.argmax(counts)]
            else:
                smoothed[i] = np.nan
        midi_rounded = smoothed

    notes_raw: List[Tuple[int, float, float]] = []
    current_pitch = None
    current_start = None
    for i, p in enumerate(midi_rounded):
        if np.isnan(p):
            if current_pitch is not None:
                notes_raw.append((int(current_pitch), current_start, float(times[i])))
                current_pitch = None
        else:
            if p != current_pitch:
                if current_pitch is not None:
                    notes_raw.append((int(current_pitch), current_start, float(times[i])))
                current_pitch = p
                current_start = float(times[i])
    if current_pitch is not None:
        notes_raw.append((int(current_pitch), current_start, float(times[-1])))

    notes_kept = [(p, s, e) for p, s, e in notes_raw if (e - s) >= min_note_duration_s]

    merged: List[Tuple[int, float, float]] = []
    for note in notes_kept:
        if merged and merged[-1][0] == note[0] and (note[1] - merged[-1][2]) < 0.1:
            merged[-1] = (merged[-1][0], merged[-1][1], note[2])
        else:
            merged.append(note)

    return merged


# -- Synthesis backends --------------------------------------------------------

def _adsr_envelope(num_samples: int, sr: int) -> np.ndarray:
    """Simple ADSR with quick attack, short decay, sustained body, gentle release.
    Shaped to feel like a struck/plucked tone rather than a continuous drone."""
    attack = max(1, int(0.005 * sr))         # 5 ms
    decay = max(1, int(0.03 * sr))           # 30 ms
    release = max(1, int(min(0.08, num_samples / sr * 0.2) * sr))
    sustain_level = 0.7
    sustain = max(0, num_samples - attack - decay - release)

    env = np.empty(num_samples, dtype=np.float32)
    pos = 0
    env[pos:pos+attack] = np.linspace(0, 1, attack, dtype=np.float32)
    pos += attack
    env[pos:pos+decay] = np.linspace(1, sustain_level, decay, dtype=np.float32)
    pos += decay
    if sustain > 0:
        env[pos:pos+sustain] = sustain_level
        pos += sustain
    env[pos:pos+release] = np.linspace(sustain_level, 0, release, dtype=np.float32)
    pos += release
    if pos < num_samples:
        env[pos:] = 0.0
    return env


def _waveform(shape: str, num_samples: int, freq: float, sr: int) -> np.ndarray:
    """Generate one period-locked waveform of the given shape."""
    t = np.arange(num_samples, dtype=np.float32) / sr
    phase = 2 * np.pi * freq * t
    if shape == "sine":
        wf = np.sin(phase)
    elif shape == "sawtooth":
        # Bandlimited-ish sawtooth: ramp from -1 to 1 each period
        wf = 2 * (t * freq - np.floor(0.5 + t * freq))
    elif shape == "triangle":
        saw = 2 * (t * freq - np.floor(0.5 + t * freq))
        wf = 2 * np.abs(saw) - 1
    elif shape == "square":
        wf = np.sign(np.sin(phase))
    else:
        # Unknown shape -> safe fallback
        wf = np.sin(phase)
    return wf.astype(np.float32)


def _synthesize_custom(
    notes: List[Tuple[int, float, float]], shape: str,
    sr: int, velocity: int,
) -> np.ndarray:
    """Render a list of notes to mono audio using a basic oscillator + ADSR."""
    if not notes:
        return np.zeros(int(0.5 * sr), dtype=np.float32)

    total_duration = max(e for _, _, e in notes) + 0.2  # tail for last release
    out = np.zeros(int(total_duration * sr) + 1, dtype=np.float32)
    amplitude = (velocity / 127.0) * 0.7  # leave headroom

    for pitch, start, end in notes:
        freq = 440.0 * 2 ** ((pitch - 69) / 12.0)
        dur = end - start
        n = int(dur * sr)
        if n <= 0:
            continue
        wf = _waveform(shape, n, freq, sr) * amplitude
        env = _adsr_envelope(n, sr)
        sample = wf * env
        start_idx = int(start * sr)
        end_idx = start_idx + n
        if end_idx > len(out):
            end_idx = len(out)
            sample = sample[:end_idx - start_idx]
        out[start_idx:end_idx] += sample

    # Soft normalize
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0:
        out = out * (0.95 / peak)
    return out


def _synthesize_fluidsynth(pm_obj, sr: int) -> Tuple[np.ndarray, str]:
    """Render via pretty_midi's fluidsynth path. Returns (audio, status_string).
    On failure returns silence with an error explanation in status_string."""
    try:
        import fluidsynth  # noqa: F401  (this is the import name of pyfluidsynth)
    except ImportError:
        return (np.zeros(int(0.5 * sr), dtype=np.float32),
                "fluidsynth unavailable: pyfluidsynth not installed. "
                "Run: python -m pip install pyfluidsynth. "
                "Falling back to sine for this run.")
    try:
        audio = pm_obj.fluidsynth(fs=sr)
        audio = np.asarray(audio, dtype=np.float32)
        return audio, "ok"
    except Exception as e:
        return (np.zeros(int(0.5 * sr), dtype=np.float32),
                f"fluidsynth render failed ({type(e).__name__}: {e}). "
                f"Falling back to sine for this run.")


# ==============================================================================
# NODE 1: Humming -> Tone (audio in, MIDI saved, MIDI data out, synth audio out)
# ==============================================================================

class NorfmareHummingToTone:
    """Converts a humming/singing audio input into a MIDI file, a MIDI data
    object (for downstream MIDI nodes), and a synth audio render suitable for
    feeding into Foundation-1 / ACE-Step audio-to-audio.

    Uses librosa's pYIN pitch tracker (no ML, no model downloads, no GPU)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "midi_filename": ("STRING", {"default": "humming"}),
                "synth_type": (
                    ["sine", "triangle", "sawtooth", "square", "fluidsynth_piano"],
                    {"default": "sine"},
                ),
                "output_sample_rate": ([16000, 22050, 32000, 44100, 48000], {"default": 44100}),
                "fmin_note": (["A1", "C2", "C3", "A3", "C4"], {"default": "C2"}),
                "fmax_note": (["C6", "C7", "C8"], {"default": "C7"}),
                "min_note_duration_ms": ("INT", {
                    "default": 100, "min": 30, "max": 1000, "step": 10,
                }),
                "pitch_smoothing_frames": ("INT", {
                    "default": 5, "min": 1, "max": 25, "step": 2,
                }),
                "note_velocity": ("INT", {"default": 100, "min": 1, "max": 127}),
                "midi_tempo_bpm": ("INT", {"default": 120, "min": 30, "max": 300}),
            },
        }

    RETURN_TYPES = ("AUDIO", "MIDI", "MIDI", "STRING", "INT")
    RETURN_NAMES = ("tone_audio", "midi_file", "midi", "midi_path", "note_count")
    FUNCTION = "run"
    CATEGORY = "Norfmare/Audio"

    def run(self, audio, midi_filename, synth_type, output_sample_rate,
            fmin_note, fmax_note, min_note_duration_ms,
            pitch_smoothing_frames, note_velocity, midi_tempo_bpm):
        librosa = _get_librosa()
        pretty_midi = _get_pretty_midi()

        mono, in_sr = _comfy_audio_to_mono_with_sr(audio)

        if pitch_smoothing_frames % 2 == 0:
            pitch_smoothing_frames += 1

        fmin_hz = float(librosa.note_to_hz(fmin_note))
        fmax_hz = float(librosa.note_to_hz(fmax_note))
        min_dur_s = min_note_duration_ms / 1000.0

        notes_tuples = _extract_notes(
            mono=mono, sr=in_sr,
            fmin_hz=fmin_hz, fmax_hz=fmax_hz,
            min_note_duration_s=min_dur_s,
            pitch_smoothing_frames=pitch_smoothing_frames,
        )

        # Build the MIDI file with the requested tempo
        pm = pretty_midi.PrettyMIDI(initial_tempo=float(midi_tempo_bpm))
        # Use Acoustic Grand Piano (program 0) as instrument; only matters for
        # fluidsynth rendering. Our custom synth ignores the program number.
        instrument = pretty_midi.Instrument(program=0)
        for pitch, start, end in notes_tuples:
            instrument.notes.append(pretty_midi.Note(
                velocity=int(note_velocity),
                pitch=int(pitch),
                start=float(start),
                end=float(end),
            ))
        pm.instruments.append(instrument)

        # Save MIDI to disk
        try:
            import folder_paths
            out_dir = os.path.join(folder_paths.get_output_directory(), "midi")
        except Exception:
            out_dir = os.path.join(os.getcwd(), "output", "midi")
        os.makedirs(out_dir, exist_ok=True)

        safe_name = "".join(c for c in midi_filename if c.isalnum() or c in "._- ")
        if not safe_name:
            safe_name = "humming"
        if not safe_name.lower().endswith(".mid"):
            safe_name = safe_name + ".mid"
        midi_path = os.path.join(out_dir, safe_name)
        pm.write(midi_path)

        # Render the audio with the chosen synth
        if synth_type == "fluidsynth_piano":
            audio_samples, status = _synthesize_fluidsynth(pm, output_sample_rate)
            if status != "ok":
                print(f"[NorfmareHummingToTone] {status}")
                # Graceful fallback: render with sine instead
                audio_samples = _synthesize_custom(
                    notes_tuples, "sine",
                    output_sample_rate, int(note_velocity),
                )
        else:
            audio_samples = _synthesize_custom(
                notes_tuples, synth_type,
                output_sample_rate, int(note_velocity),
            )

        # Final safety normalize
        peak = float(np.max(np.abs(audio_samples))) if audio_samples.size else 0.0
        if peak > 0:
            audio_samples = audio_samples * (0.95 / peak)

        # Build the rich MIDI data object for downstream norfmare nodes
        notes_list = [
            {
                "pitch": int(pitch),
                "start": float(start),
                "end": float(end),
                "velocity": int(note_velocity),
            }
            for pitch, start, end in notes_tuples
        ]
        duration = max((n["end"] for n in notes_list), default=0.0)
        midi_obj = {
            "pretty_midi": pm,
            "midi_path": midi_path,
            "notes": notes_list,
            "tempo": float(midi_tempo_bpm),
            "duration": float(duration),
            "note_count": len(notes_list),
        }

        # Also load the file we just wrote as a mido.MidiFile so it's
        # compatible with the standard "MIDI" type used by Ryan's nodes
        # and most other MIDI nodes in ComfyUI.
        mido = _get_mido()
        try:
            mido_file = mido.MidiFile(midi_path)
        except Exception as e:
            print(f"[NorfmareHummingToTone] Failed to load saved MIDI via mido: {e}")
            # Build an empty MidiFile as a safe fallback so the workflow doesn't crash
            mido_file = mido.MidiFile()
            mido_file.tracks.append(mido.MidiTrack())

        return (
            _numpy_to_comfy_audio(audio_samples, output_sample_rate),
            mido_file,
            midi_obj,
            midi_path,
            len(notes_list),
        )


# ==============================================================================
# NODE 2: Audio Analysis (BPM + Key)
# ==============================================================================

class NorfmareAudioAnalysis:
    """Detects BPM and key of an audio input. Useful for building accurate
    Foundation-1 / ACE-Step prompts that match what you actually hummed."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
            },
            "optional": {
                "bpm_hint": ("INT", {
                    "default": 0, "min": 0, "max": 300,
                    "tooltip": "0 = autodetect. Non-zero overrides.",
                }),
            },
        }

    RETURN_TYPES = ("INT", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("bpm", "key", "key_confidence", "summary")
    FUNCTION = "run"
    CATEGORY = "Norfmare/Audio"

    def run(self, audio, bpm_hint=0):
        librosa = _get_librosa()
        mono, sr = _comfy_audio_to_mono_with_sr(audio)

        if bpm_hint and bpm_hint > 0:
            bpm = int(bpm_hint)
        else:
            try:
                tempo, _ = librosa.beat.beat_track(y=mono, sr=sr)
                bpm = int(round(float(np.atleast_1d(tempo)[0])))
            except Exception:
                bpm = 120

        try:
            chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
            chroma_mean = chroma.mean(axis=1)
            key, confidence = _detect_key(chroma_mean)
        except Exception:
            key, confidence = "Unknown", 0.0

        summary = f"{bpm} BPM, {key}"
        return (bpm, key, float(confidence), summary)


# ==============================================================================
# Registrations
# ==============================================================================
# NOTE: The class name changed from NorfmareHummingToPiano -> NorfmareHummingToTone
# in this version. Old workflows will need to re-add the node.

NORFMARE_HUMMING_NODE_CLASS_MAPPINGS = {
    "NorfmareHummingToTone": NorfmareHummingToTone,
    "NorfmareAudioAnalysis": NorfmareAudioAnalysis,
}

NORFMARE_HUMMING_NODE_DISPLAY_NAME_MAPPINGS = {
    "NorfmareHummingToTone": "Humming → Tone + MIDI (Norfmare)",
    "NorfmareAudioAnalysis": "Audio Analysis BPM + Key (Norfmare)",
}
