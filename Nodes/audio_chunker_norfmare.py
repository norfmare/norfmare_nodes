"""
audio_chunker_norfmare.py — drop into norfmare_nodes/ alongside
relay_length_norfmare.py (it imports the timeline helpers from it).

One node, three directions, because the two projects need opposite things:

  "fit audio to frames"   the clip length is the authority. Audio is trimmed or
                          silence-padded to exactly total_frames / fps.
                          -> music video: timing is a creative decision.

  "fit frames to audio"   the audio is the authority. The frame count is
                          measured off the incoming chunk and snapped UP so
                          narration is never clipped, then the audio is padded
                          to sit exactly on that count.
                          -> podcast: each 20s-ish narration chunk decides its
                             own clip length, which is what kills the old
                             frame-count-vs-chunk-length drift.

  "slice running offset"  one long source (a whole song) cut at clip N's place
                          on the timeline, read from the same prompt file the
                          video node reads, so the two cannot disagree.

Optionally writes the matched chunk to disk numbered (01_clip.wav, ...) so an
existing FolderAudioLoader in by_number mode picks it up with no rewiring.
"""

import math
import os
import wave

import numpy as np
import torch

try:
    from .relay_length_norfmare import (
        clip_plan, parse_relay_file, snap_frames,
    )
except ImportError:  # loaded as a flat module
    from relay_length_norfmare import (
        clip_plan, parse_relay_file, snap_frames,
    )


# ------------------------------------------------------------------ utilities

def _waveform(audio):
    """Return a [batch, channels, samples] float tensor and the sample rate."""
    if not isinstance(audio, dict) or "waveform" not in audio:
        raise ValueError("Expected an AUDIO input (waveform + sample_rate).")
    wave_tensor = audio["waveform"]
    if wave_tensor.dim() == 2:
        wave_tensor = wave_tensor.unsqueeze(0)
    return wave_tensor, int(audio.get("sample_rate", 44100))


def _fit(wave_tensor, target_samples, pad_mode="silence"):
    """Trim or pad the sample dimension to exactly target_samples."""
    have = wave_tensor.shape[-1]
    if have == target_samples:
        return wave_tensor, 0, 0

    if have > target_samples:
        return wave_tensor[..., :target_samples], have - target_samples, 0

    shortfall = target_samples - have
    if pad_mode == "hold last" and have > 0:
        tail = wave_tensor[..., -1:].repeat(1, 1, shortfall)
    elif pad_mode == "loop" and have > 0:
        repeats = int(math.ceil(shortfall / float(have)))
        tail = wave_tensor.repeat(1, 1, repeats)[..., :shortfall]
    else:
        tail = torch.zeros(wave_tensor.shape[0], wave_tensor.shape[1],
                           shortfall, dtype=wave_tensor.dtype,
                           device=wave_tensor.device)
    return torch.cat([wave_tensor, tail], dim=-1), 0, shortfall


def _write_wav(path, wave_tensor, sample_rate):
    """Save 16-bit PCM. Uses torchaudio when present, stdlib otherwise."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        import torchaudio
        torchaudio.save(path, wave_tensor[0].cpu(), sample_rate)
        return
    except Exception:
        pass

    data = wave_tensor[0].cpu().numpy()
    data = np.clip(data, -1.0, 1.0)
    interleaved = (data.T * 32767.0).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(int(data.shape[0]))
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(interleaved.tobytes())


# ---------------------------------------------------------------------- node

class AudioChunkerNorfmare:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "mode": (["fit audio to frames", "fit frames to audio",
                          "slice running offset"],),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
            },
            "optional": {
                "total_frames": ("INT", {"default": 0, "min": 0,
                                         "max": 1000000, "forceInput": True}),
                "index": ("INT", {"default": 1, "min": 1, "max": 100000}),
                "lengths_file": ("STRING", {"default": ""}),
                "default_seconds": ("FLOAT", {"default": 10.0, "min": 0.1,
                                              "max": 600.0, "step": 0.1}),
                "round_mode": (["up", "nearest", "down"],),
                "pad_mode": (["silence", "hold last", "loop"],),
                "modulus": ("INT", {"default": 8, "min": 1, "max": 64}),
                "base": ("INT", {"default": 1, "min": 0, "max": 64}),
                "write_folder": ("STRING", {"default": ""}),
                "filename_prefix": ("STRING", {"default": "clip"}),
                "pad_width": ("INT", {"default": 2, "min": 1, "max": 8}),
                "min_seconds": ("FLOAT", {"default": 0.0, "min": 0.0,
                                         "max": 600.0, "step": 0.1}),
                "lead_in_seconds": ("FLOAT", {"default": 0.0, "min": 0.0,
                                             "max": 30.0, "step": 0.05}),
                "tail_seconds": ("FLOAT", {"default": 0.0, "min": 0.0,
                                          "max": 30.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("AUDIO", "INT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("audio", "total_frames", "seconds", "start_seconds",
                    "report")
    FUNCTION = "run"
    CATEGORY = "Norfmare/video"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, audio, mode, fps, total_frames=0, index=1, lengths_file="",
            default_seconds=10.0, round_mode="up", pad_mode="silence",
            modulus=8, base=1, write_folder="", filename_prefix="clip",
            pad_width=2, min_seconds=0.0, lead_in_seconds=0.0,
            tail_seconds=0.0):

        wave_tensor, sample_rate = _waveform(audio)
        start_seconds = 0.0
        notes = []

        # silence around the speech, added BEFORE anything is measured so the
        # clip length accounts for it
        for seconds, where in ((lead_in_seconds, "lead"),
                               (tail_seconds, "tail")):
            if seconds <= 0:
                continue
            pad = torch.zeros(wave_tensor.shape[0], wave_tensor.shape[1],
                              int(round(seconds * sample_rate)),
                              dtype=wave_tensor.dtype,
                              device=wave_tensor.device)
            wave_tensor = (torch.cat([pad, wave_tensor], dim=-1)
                           if where == "lead"
                           else torch.cat([wave_tensor, pad], dim=-1))
            notes.append(f"{seconds:.2f}s of {where} silence")

        source_samples = wave_tensor.shape[-1]

        if mode == "fit frames to audio":
            source_seconds = source_samples / float(sample_rate)
            wanted = max(source_seconds, float(min_seconds))
            frames = snap_frames(wanted, fps, modulus, base, round_mode)
            if min_seconds and wanted > source_seconds:
                notes.append(
                    f"audio {source_seconds:.3f}s below the {min_seconds:.2f}s "
                    f"floor -> {frames} frames")
            else:
                notes.append(f"audio {source_seconds:.3f}s -> {frames} frames")

        elif mode == "slice running offset":
            if not lengths_file:
                raise ValueError(
                    "slice running offset needs lengths_file — point it at the "
                    "same prompt file the video node reads.")
            scenarios = parse_relay_file(lengths_file)
            plan = clip_plan(scenarios, default_seconds, fps, modulus, base,
                             "nearest")
            if index - 1 >= len(plan):
                raise IndexError(
                    f"index {index} past end ({len(plan)} scenarios in "
                    f"{os.path.basename(lengths_file)})")
            entry = plan[index - 1]
            frames = entry["frames"]
            start_seconds = entry["start"]

            # accumulate in SAMPLES, not seconds, so consecutive slices butt up
            # against each other exactly instead of drifting a sample at a time
            begin = 0
            for earlier in plan[:index - 1]:
                begin += int(round(earlier["frames"] / float(fps)
                                   * sample_rate))
            wave_tensor = wave_tensor[..., begin:]
            notes.append(
                f"clip {entry['number']} starts {start_seconds:.3f}s into the "
                f"source, {frames} frames")
            if entry["target_end"] is not None:
                landed = start_seconds + frames / float(fps)
                notes.append(
                    f"cue wanted {entry['target_end']:.3f}s, landed "
                    f"{landed:.3f}s ({landed - entry['target_end']:+.3f}s)")

        else:  # fit audio to frames
            if not total_frames:
                raise ValueError(
                    "fit audio to frames needs total_frames — wire it from the "
                    "Relay Prompt Cycler.")
            frames = int(total_frames)
            notes.append(f"target {frames} frames from upstream")

        target_samples = int(round(frames / float(fps) * sample_rate))
        wave_tensor, trimmed, padded = _fit(wave_tensor, target_samples,
                                            pad_mode)

        if trimmed:
            notes.append(f"trimmed {trimmed / sample_rate:.3f}s off the tail")
        if padded:
            notes.append(f"padded {padded / sample_rate:.3f}s of {pad_mode}")

        out_audio = {"waveform": wave_tensor, "sample_rate": sample_rate}
        seconds = target_samples / float(sample_rate)

        if write_folder.strip():
            name = (f"{str(index).zfill(pad_width)}_{filename_prefix}.wav"
                    if filename_prefix else
                    f"{str(index).zfill(pad_width)}.wav")
            path = os.path.join(write_folder.strip(), name)
            try:
                _write_wav(path, wave_tensor, sample_rate)
                notes.append(f"wrote {name}")
            except Exception as error:
                notes.append(f"WRITE FAILED: {error}")

        report = (f"{mode}: {frames} frames = {seconds:.3f}s at {fps}fps\n  "
                  + "\n  ".join(notes))
        return (out_audio, frames, seconds, start_seconds, report)


class AudioChunkPlanNorfmare:
    """Print the whole timeline before you render anything.

    Reads the prompt file and reports every clip's frame count, start time and
    where its cue landed. No audio, no render — just the numbers, so a bad
    duration tag shows up before it costs you a generation.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lengths_file": ("STRING", {"default": ""}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "default_seconds": ("FLOAT", {"default": 10.0, "min": 0.1,
                                              "max": 600.0, "step": 0.1}),
            },
            "optional": {
                "round_mode": (["nearest", "up", "down"],),
                "modulus": ("INT", {"default": 8, "min": 1, "max": 64}),
                "base": ("INT", {"default": 1, "min": 0, "max": 64}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "FLOAT")
    RETURN_NAMES = ("report", "clip_count", "total_seconds")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Norfmare/video"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, lengths_file, fps, default_seconds, round_mode="nearest",
            modulus=8, base=1):
        scenarios = parse_relay_file(lengths_file)
        plan = clip_plan(scenarios, default_seconds, fps, modulus, base,
                         round_mode)

        lines = [f"{len(plan)} clips at {fps}fps",
                 "  n | frames |    start |      end | dur   | cue drift"]
        for entry in plan:
            end = entry["start"] + entry["duration"]
            if entry["target_end"] is None:
                drift = "     —"
            else:
                drift = f"{end - entry['target_end']:+.3f}s"
            lines.append(
                f"  {str(entry['number']).rjust(2)} | "
                f"{str(entry['frames']).rjust(6)} | "
                f"{entry['start']:8.3f} | {end:8.3f} | "
                f"{entry['duration']:5.2f} | {drift}")

        total = sum(e["duration"] for e in plan)
        lines.append(f"  total {total:.3f}s")
        report = "\n".join(lines)
        print("[AudioChunkPlanNorfmare]\n" + report)
        return (report, len(plan), total)


NODE_CLASS_MAPPINGS = {
    "AudioChunkerNorfmare": AudioChunkerNorfmare,
    "AudioChunkPlanNorfmare": AudioChunkPlanNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AudioChunkerNorfmare": "Audio Chunker (Norfmare)",
    "AudioChunkPlanNorfmare": "Audio Chunk Plan (Norfmare)",
}
