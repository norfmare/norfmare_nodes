"""
Norfmare - Save Audio
=====================
Saves an AUDIO input to a folder of your choice, numbered in order:

    <prefix>_00001_.wav
    <prefix>_00002_.wav
    ...

Mirrors how Save Image / Save Video behave: it's an output node, it
auto-increments the counter, and a batch of audio is written as
consecutive numbered files.

Drop this file into:  ComfyUI/custom_nodes/norfmare_nodes/
Then register it (see the note at the bottom of this file).
"""

import os
import shutil
import subprocess

import numpy as np
import torch
import torchaudio

try:
    import soundfile as sf
except Exception:
    sf = None

try:
    import folder_paths
except Exception:  # running outside ComfyUI
    folder_paths = None


class SaveAudioNorfmare:
    def __init__(self):
        if folder_paths is not None:
            self.output_dir = folder_paths.get_output_directory()
        else:
            self.output_dir = os.getcwd()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "output_folder": ("STRING", {"default": "audio"}),
                "filename_prefix": ("STRING", {"default": "audio"}),
                "format": (["wav", "flac", "mp3"], {"default": "wav"}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_audio"
    OUTPUT_NODE = True
    CATEGORY = "Norfmare/audio"

    # ---- helpers --------------------------------------------------------

    def _resolve_folder(self, output_folder):
        """Absolute path -> use as-is (no UI preview).
        Relative path -> placed under ComfyUI/output/<folder> (previews work)."""
        output_folder = (output_folder or "").strip()
        if not output_folder:
            output_folder = "audio"

        if os.path.isabs(output_folder):
            full = os.path.normpath(output_folder)
            subfolder = None  # outside the output dir, so no /view preview
        else:
            full = os.path.normpath(os.path.join(self.output_dir, output_folder))
            subfolder = output_folder.replace("\\", "/")

        os.makedirs(full, exist_ok=True)
        return full, subfolder

    def _next_counter(self, folder, prefix):
        """Find the highest existing <prefix>_NNNNN_ number and continue from it.
        Counts across all file extensions so numbering stays in sync."""
        max_n = 0
        prefix_us = prefix + "_"
        try:
            names = os.listdir(folder)
        except FileNotFoundError:
            return 1
        for name in names:
            if not name.startswith(prefix_us):
                continue
            digits = name[len(prefix_us):].split("_", 1)[0]
            if digits.isdigit():
                max_n = max(max_n, int(digits))
        return max_n + 1

    @staticmethod
    def _sf_write(path, wf, sample_rate):
        """soundfile expects [T, C]; wf arrives as [C, T]."""
        arr = wf.detach().cpu().numpy()
        if arr.ndim == 2:
            arr = arr.T
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        sf.write(path, arr, int(sample_rate))

    def _write(self, wf, sample_rate, path, fmt):
        """Write one [C, T] waveform. Returns the actual path written.
        soundfile first (torchaudio.save requires torchcodec since
        torchaudio 2.9 and fails on installs without it)."""
        fmt = fmt.lower()

        if fmt in ("wav", "flac"):
            if sf is not None:
                self._sf_write(path, wf, sample_rate)
            else:
                torchaudio.save(path, wf, sample_rate)
            return path

        # mp3: soundfile (libsndfile >= 1.1 has mp3), then ffmpeg, then wav
        if sf is not None:
            try:
                self._sf_write(path, wf, sample_rate)
                return path
            except Exception:
                pass
        else:
            try:
                torchaudio.save(path, wf, sample_rate)
                return path
            except Exception:
                pass

        wav_tmp = os.path.splitext(path)[0] + ".__tmp__.wav"
        if sf is not None:
            self._sf_write(wav_tmp, wf, sample_rate)
        else:
            torchaudio.save(wav_tmp, wf, sample_rate)

        if shutil.which("ffmpeg"):
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", wav_tmp, "-b:a", "320k", path],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.remove(wav_tmp)
                return path
            except Exception:
                pass

        wav_final = os.path.splitext(path)[0] + ".wav"
        os.replace(wav_tmp, wav_final)
        print("[Norfmare SaveAudio] mp3 encoding unavailable; saved WAV instead "
              "(install ffmpeg or choose wav/flac).")
        return wav_final

    # ---- main -----------------------------------------------------------

    def save_audio(self, audio, output_folder, filename_prefix, format):
        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])

        if not torch.is_tensor(waveform):
            waveform = torch.as_tensor(waveform)
        if waveform.dim() == 1:        # [T]    -> [1, 1, T]
            waveform = waveform.unsqueeze(0).unsqueeze(0)
        elif waveform.dim() == 2:      # [C, T] -> [1, C, T]
            waveform = waveform.unsqueeze(0)

        folder, subfolder = self._resolve_folder(output_folder)
        counter = self._next_counter(folder, filename_prefix)

        results, saved = [], []
        for i in range(waveform.shape[0]):
            wf = torch.clamp(waveform[i].cpu().float(), -1.0, 1.0)
            filename = f"{filename_prefix}_{counter:05d}_.{format}"
            path = os.path.join(folder, filename)
            written = self._write(wf, sample_rate, path, format)
            saved.append(written)
            if subfolder is not None:
                results.append({
                    "filename": os.path.basename(written),
                    "subfolder": subfolder,
                    "type": "output",
                })
            counter += 1

        print(f"[Norfmare SaveAudio] saved {len(saved)} file(s) to {folder}")
        for p in saved:
            print(f"  -> {os.path.basename(p)}")

        ui = {"text": [f"{len(saved)} file(s) -> {folder}"]}
        if subfolder is not None and results:
            ui["audio"] = results  # lets ComfyUI preview the saved audio
        return {"ui": ui}


NODE_CLASS_MAPPINGS = {
    "SaveAudioNorfmare": SaveAudioNorfmare,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveAudioNorfmare": "Save Audio (Norfmare)",
}

# ---------------------------------------------------------------------------
# REGISTER in norfmare_nodes/__init__.py by adding:
#
#   from .save_audio_norfmare import (
#       NODE_CLASS_MAPPINGS as _sa_cls,
#       NODE_DISPLAY_NAME_MAPPINGS as _sa_disp,
#   )
#   NODE_CLASS_MAPPINGS.update(_sa_cls)
#   NODE_DISPLAY_NAME_MAPPINGS.update(_sa_disp)
#
# (then restart ComfyUI)
# ---------------------------------------------------------------------------
