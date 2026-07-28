import os
import re
import math
import json
import random
import glob
import torch
import numpy as np

# torchaudio and soundfile are used only by the audio helpers below. They are
# imported softly so that a half-installed environment (e.g. requirements not
# pip-installed) never takes the whole node pack down at import time. Image-only
# nodes keep working; audio nodes raise a clear, actionable error at run time.
try:
    import torchaudio
except Exception:
    torchaudio = None

try:
    import soundfile as sf
except Exception:
    sf = None
from PIL import Image, ImageOps
import sys
import subprocess
import shutil
import time
import datetime

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")

# ---------------------------------------------------------------------------
# Reset latch helper
# ---------------------------------------------------------------------------
_RESET_LATCHES = {}
def _consume_reset(latch_key, toggle_state):
    previously_armed = _RESET_LATCHES.get(latch_key, False)
    if toggle_state and not previously_armed:
        _RESET_LATCHES[latch_key] = True
        return True
    if not toggle_state:
        _RESET_LATCHES[latch_key] = False
    return False

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clean_path(p):
    return p.strip().strip('"').strip("'") if p else ""

def _list_files(folder_path, extensions):
    return sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith(extensions)
        and os.path.isfile(os.path.join(folder_path, f))
    )

def _load_audio_file(path):
    if torchaudio is not None:
        try:
            waveform, sample_rate = torchaudio.load(path)
            return waveform, int(sample_rate)
        except Exception:
            pass
    if sf is not None:
        data, sample_rate = sf.read(path, always_2d=True, dtype="float32")
        data = data.T
        waveform = torch.from_numpy(np.ascontiguousarray(data))
        return waveform, int(sample_rate)
    raise RuntimeError(
        "Loading audio needs 'torchaudio' or 'soundfile', but neither is "
        "installed in this ComfyUI Python. Run: "
        "pip install -r requirements.txt (into ComfyUI's own Python)."
    )

def _save_audio_file(path, waveform, sample_rate):
    arr = waveform.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr.T
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if sf is None:
        raise RuntimeError(
            "Saving audio needs 'soundfile', which is not installed in this "
            "ComfyUI Python. Run: pip install -r requirements.txt "
            "(into ComfyUI's own Python)."
        )
    sf.write(path, arr, int(sample_rate))

def _load_image_as_tensor(filepath):
    img = Image.open(filepath)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0)
    return tensor

def _audio_to_mono_16k_numpy(audio):
    if isinstance(audio, str):
        path = _clean_path(audio)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Audio file not found: {path}")
        waveform, sample_rate = _load_audio_file(path)
    elif isinstance(audio, dict) and "waveform" in audio and "sample_rate" in audio:
        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if waveform.dim() == 3:
            waveform = waveform[0]
    else:
        raise TypeError("audio must be a file path (STRING) or a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'.")
    waveform = waveform.detach().cpu().float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16000:
        if torchaudio is None:
            raise RuntimeError(
                "Resampling audio to 16 kHz needs 'torchaudio', which is not "
                "installed in this ComfyUI Python. Run: "
                "pip install -r requirements.txt (into ComfyUI's own Python)."
            )
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)
    return waveform.squeeze(0).numpy().astype(np.float32)

def _get_output_dir():
    try:
        import folder_paths as _comfy_folder_paths
        return _comfy_folder_paths.get_output_directory()
    except Exception:
        d = os.path.join(os.getcwd(), "output")
        os.makedirs(d, exist_ok=True)
        return d

def _comfy_output_dir():
    try:
        import folder_paths as _comfy_folder_paths
        return os.path.abspath(_comfy_folder_paths.get_output_directory())
    except Exception:
        return os.path.abspath(os.path.join(os.getcwd(), "output"))

def _comfy_temp_dir():
    try:
        import folder_paths as _comfy_folder_paths
        return os.path.abspath(_comfy_folder_paths.get_temp_directory())
    except Exception:
        return os.path.abspath(os.path.join(os.getcwd(), "temp"))

def _resolve_save_folder(user_path):
    user_path = _clean_path(user_path)
    if not user_path:
        return _comfy_output_dir()
    if os.path.isabs(user_path):
        return os.path.abspath(user_path)
    return os.path.abspath(os.path.join(_comfy_output_dir(), user_path))

_NUMBERED_FILE_RE_CACHE = {}
def _numbered_file_regex(prefix, ext):
    key = (prefix, ext.lower())
    rx = _NUMBERED_FILE_RE_CACHE.get(key)
    if rx is None:
        rx = re.compile(rf"^{re.escape(prefix)}_(\d+)\.{re.escape(ext.lower())}$", re.IGNORECASE)
        _NUMBERED_FILE_RE_CACHE[key] = rx
    return rx

def _scan_highest_number(folder, prefix, ext):
    if not os.path.isdir(folder):
        return None
    rx = _numbered_file_regex(prefix, ext)
    highest = None
    for name in os.listdir(folder):
        m = rx.match(name)
        if m:
            n = int(m.group(1))
            if highest is None or n > highest:
                highest = n
    return highest

def _decide_start_index(folder, prefix, ext, start_number, overwrite, reset_fired):
    start_number = int(start_number)
    if overwrite or reset_fired:
        return start_number
    highest = _scan_highest_number(folder, prefix, ext)
    if highest is None:
        return start_number
    return max(start_number, int(highest) + 1)

def _is_inside(child, parent):
    try:
        child_abs = os.path.abspath(child)
        parent_abs = os.path.abspath(parent)
        return os.path.commonpath([child_abs, parent_abs]) == parent_abs
    except Exception:
        return False

def _preview_payload_for_file(abs_path):
    out_dir = _comfy_output_dir()
    tmp_dir = _comfy_temp_dir()
    if _is_inside(abs_path, out_dir):
        rel = os.path.relpath(abs_path, out_dir).replace("\\", "/")
        subfolder, filename = os.path.split(rel)
        return {"filename": filename, "subfolder": subfolder, "type": "output"}
    try:
        os.makedirs(tmp_dir, exist_ok=True)
        tag = f"norfmare_{abs(hash(abs_path)) % (10 ** 8):08d}_{os.path.basename(abs_path)}"
        tmp_path = os.path.join(tmp_dir, tag)
        shutil.copyfile(abs_path, tmp_path)
        return {"filename": os.path.basename(tmp_path), "subfolder": "", "type": "temp"}
    except Exception as e:
        print(f"[Norfmare] preview copy failed for {abs_path}: {e}")
        return None

def _is_installed(module_name):
    # Catch *any* exception, not just ImportError: on Windows, importing a
    # module whose native CUDA DLLs are missing/mismatched raises OSError
    # (WinError 126), not ImportError. Treating that as "not usable" here keeps
    # a broken CUDA runtime from crashing the whole pack at import time.
    try:
        import importlib
        importlib.import_module(module_name)
        return True
    except Exception:
        return False

def _pip_install(packages, label=""):
    if isinstance(packages, str):
        packages = [packages]
    cmd = [sys.executable, "-m", "pip", "install", "--no-input"] + list(packages)
    label = label or " ".join(packages)
    print(f"[Norfmare] Installing {label} (one-time, may take a minute)...")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-15:]
            print(f"[Norfmare] pip install failed for {label}.")
            for ln in tail:
                print(f"  {ln}")
            return False
        print(f"[Norfmare] Installed {label}.")
        return True
    except subprocess.TimeoutExpired:
        print(f"[Norfmare] pip install for {label} timed out after 10 minutes.")
        return False
    except Exception as e:
        print(f"[Norfmare] pip install for {label} errored: {e}")
        return False

def _ensure_faster_whisper():
    if os.environ.get("NORFMARE_NO_AUTO_INSTALL") == "1":
        return _is_installed("faster_whisper")
    if not _is_installed("faster_whisper"):
        if not _pip_install("faster-whisper", label="faster-whisper"):
            return False
    if os.name == "nt":
        need_cublas = not _is_installed("nvidia.cublas")
        need_cudnn = not _is_installed("nvidia.cudnn")
        if need_cublas or need_cudnn:
            pkgs = []
            if need_cublas: pkgs.append("nvidia-cublas-cu12")
            if need_cudnn: pkgs.append("nvidia-cudnn-cu12==9.*")
            _pip_install(pkgs, label="NVIDIA cuBLAS / cuDNN runtime")
    return _is_installed("faster_whisper")

def _register_nvidia_dll_dirs():
    if os.name != "nt":
        return []
    if not hasattr(os, "add_dll_directory"):
        return []
    registered = []
    try:
        import importlib
        for pkg in ("nvidia.cublas", "nvidia.cudnn"):
            try:
                mod = importlib.import_module(pkg)
            except ImportError:
                continue
            base = os.path.dirname(mod.__file__)
            bin_dir = os.path.join(base, "bin")
            if os.path.isdir(bin_dir):
                try:
                    os.add_dll_directory(bin_dir)
                    registered.append(bin_dir)
                except OSError:
                    pass
                if bin_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    except Exception as e:
        print(f"[Norfmare] DLL dir registration skipped: {e}")
    return registered

try:
    _FW_INSTALL_OK = _ensure_faster_whisper()
except Exception as e:
    print(f"[Norfmare] faster-whisper setup skipped: {e}")
    _FW_INSTALL_OK = False

try:
    _NVIDIA_DLL_DIRS = _register_nvidia_dll_dirs()
except Exception as e:
    print(f"[Norfmare] NVIDIA DLL dir registration skipped: {e}")
    _NVIDIA_DLL_DIRS = []
if _NVIDIA_DLL_DIRS:
    print(f"[Norfmare] Registered NVIDIA DLL dirs: {len(_NVIDIA_DLL_DIRS)} folder(s)")

try:
    from faster_whisper import WhisperModel as _WhisperModel
    _FASTER_WHISPER_AVAILABLE = True
    _FASTER_WHISPER_IMPORT_ERROR = None
except Exception as e:
    _FASTER_WHISPER_AVAILABLE = False
    _FASTER_WHISPER_IMPORT_ERROR = e
    _WhisperModel = None

_WHISPER_MODEL_CACHE = {}
def _get_whisper_model(model_size, device, compute_type):
    if not _FASTER_WHISPER_AVAILABLE:
        raise RuntimeError(f"TimecodedTranscribe could not load faster-whisper.\nAuto-install was attempted but failed. Try installing manually:\n    python -m pip install faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*\nOriginal import error: {_FASTER_WHISPER_IMPORT_ERROR}")
    key = (model_size, device, compute_type)
    if key not in _WHISPER_MODEL_CACHE:
        _WHISPER_MODEL_CACHE[key] = _WhisperModel(model_size, device=device, compute_type=compute_type)
    return _WHISPER_MODEL_CACHE[key]

# ---------------------------------------------------------------------------
# Surgical slicer helpers
# ---------------------------------------------------------------------------
def _find_lowest_energy_sample(mono_wave, sr, target_time_s, search_window_ms):
    target_sample = int(target_time_s * sr)
    window_samples = int(search_window_ms / 1000 * sr)
    start = max(0, target_sample - window_samples)
    end = min(len(mono_wave), target_sample + window_samples)
    if end - start < 2:
        return min(target_sample, len(mono_wave) - 1)
    region = mono_wave[start:end]
    energy = region * region
    smooth_size = max(1, int(0.005 * sr))
    if len(energy) > smooth_size:
        kernel = np.ones(smooth_size, dtype=np.float32) / smooth_size
        smoothed = np.convolve(energy, kernel, mode='same')
    else:
        smoothed = energy
    return start + int(np.argmin(smoothed))

def _snap_to_zero_crossing(mono_wave, sample_idx, search_samples=50):
    start = max(0, sample_idx - search_samples)
    end = min(len(mono_wave) - 1, sample_idx + search_samples)
    if end - start < 2:
        return sample_idx
    region = mono_wave[start:end + 1]
    signs = np.sign(region)
    signs[signs == 0] = 1
    crossings = np.where(np.diff(signs) != 0)[0]
    if len(crossings) == 0:
        return sample_idx
    relative_target = sample_idx - start
    nearest = crossings[np.argmin(np.abs(crossings - relative_target))]
    return start + int(nearest)

def _crossfade_concat(segments, crossfade_samples):
    if not segments:
        return None
    if len(segments) == 1:
        return segments[0]
    result = segments[0]
    for nxt in segments[1:]:
        if (crossfade_samples == 0 or result.shape[1] < crossfade_samples or nxt.shape[1] < crossfade_samples):
            result = np.concatenate([result, nxt], axis=1)
            continue
        fade_in = np.sqrt(np.linspace(0.0, 1.0, crossfade_samples, dtype=np.float32))
        fade_out = np.sqrt(np.linspace(1.0, 0.0, crossfade_samples, dtype=np.float32))
        tail = result[:, -crossfade_samples:] * fade_out
        head = nxt[:, :crossfade_samples] * fade_in
        crossfaded = tail + head
        result = np.concatenate([result[:, :-crossfade_samples], crossfaded, nxt[:, crossfade_samples:]], axis=1)
    return result

# ---------------------------------------------------------------------------
# Prompt/Text helpers
# ---------------------------------------------------------------------------
_PROMPT_BOUNDARY = re.compile(r"^[ \t]*(\d+)\.[ \t]*", re.MULTILINE)
def _parse_prompts(text):
    if not text or not text.strip():
        return []
    matches = list(_PROMPT_BOUNDARY.finditer(text))
    if not matches:
        return []
    prompts = []
    for i, m in enumerate(matches):
        number = int(m.group(1))
        content_start = m.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[content_start:content_end].strip()
        content = re.sub(r"\s+", " ", content).strip()
        if content:
            prompts.append((number, content))
    return prompts

_SCENARIO_BOUNDARY = re.compile(r"^[ \t]*(\d+)\.[ \t]*GLOBAL[ \t]*:[ \t]*(.*)$", re.MULTILINE | re.IGNORECASE)
_SEGMENT_LINE = re.compile(r"^[ \t]+(\d+)[ \t]*:[ \t]*(.*)$", re.MULTILINE)
def _parse_multishot_scenarios(text):
    if not text or not text.strip():
        return []
    boundaries = list(_SCENARIO_BOUNDARY.finditer(text))
    if not boundaries:
        return []
    scenarios = []
    for i, m in enumerate(boundaries):
        global_prompt = m.group(2).strip()
        body_start = m.end()
        body_end = boundaries[i + 1].start() if i + 1 < len(boundaries) else len(text)
        body = text[body_start:body_end]
        extra_global_lines = []
        segments = []
        for line in body.split("\n"):
            seg_match = _SEGMENT_LINE.match(line)
            if seg_match:
                length = int(seg_match.group(1))
                prompt = seg_match.group(2).strip()
                if prompt and length > 0:
                    segments.append((length, prompt))
            else:
                stripped = line.strip()
                if stripped and not segments:
                    extra_global_lines.append(stripped)
        if extra_global_lines:
            global_prompt = (global_prompt + " " + " ".join(extra_global_lines)).strip()
        if not segments:
            continue
        scenarios.append({"scenario_number": int(m.group(1)), "global": global_prompt, "segments": segments})
    return scenarios

# ---------------------------------------------------------------------------
# Media saving helpers
# ---------------------------------------------------------------------------
def _tensor_to_pil(image_tensor):
    arr = image_tensor.detach().cpu().numpy()
    arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[-1] == 1):
        return Image.fromarray(arr if arr.ndim == 2 else arr[..., 0], mode="L")
    if arr.shape[-1] == 4:
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr, mode="RGB")

def _save_pil(pil, abs_path, fmt, quality):
    fmt = fmt.lower()
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    if fmt == "png":
        pil.save(abs_path, format="PNG", compress_level=4)
    elif fmt in ("jpg", "jpeg"):
        if pil.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", pil.size, (0, 0, 0))
            bg.paste(pil, mask=pil.split()[-1])
            pil = bg
        elif pil.mode != "RGB":
            pil = pil.convert("RGB")
        pil.save(abs_path, format="JPEG", quality=int(quality), optimize=True, subsampling=0)
    elif fmt == "webp":
        pil.save(abs_path, format="WEBP", quality=int(quality), method=4)
    else:
        raise ValueError(f"Unsupported image format: {fmt}")

_FFMPEG_PATH_CACHE = {"path": None, "checked": False}
def _ffmpeg_executable():
    if _FFMPEG_PATH_CACHE["checked"]:
        return _FFMPEG_PATH_CACHE["path"]
    _FFMPEG_PATH_CACHE["checked"] = True
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and os.path.isfile(path):
            _FFMPEG_PATH_CACHE["path"] = path
            return path
    except Exception:
        pass
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        _FFMPEG_PATH_CACHE["path"] = sys_ffmpeg
        return sys_ffmpeg
    _FFMPEG_PATH_CACHE["path"] = None
    return None

def _frames_to_uint8_rgb(images):
    arr = images.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)

def _save_audio_to_temp_wav(audio):
    if audio is None:
        return None
    if not isinstance(audio, dict) or "waveform" not in audio:
        return None
    tmp_dir = _comfy_temp_dir()
    os.makedirs(tmp_dir, exist_ok=True)
    tag = f"norfmare_audio_{os.getpid()}_{random.randint(0, 10 ** 9):09d}.wav"
    wav_path = os.path.join(tmp_dir, tag)
    wf = audio["waveform"]
    if wf.dim() == 3:
        wf = wf[0]
    _save_audio_file(wav_path, wf, audio["sample_rate"])
    return wav_path

def _encode_video_via_ffmpeg(frames_uint8, fps, out_path, fmt, codec, crf, pix_fmt, audio_path):
    import time
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found. Install with `pip install imageio-ffmpeg` or put a system ffmpeg on PATH.")
    B, H, W, _ = frames_uint8.shape
    fmt = fmt.lower()
    codec = (codec or "auto").lower()
    vfilters = []
    audio_args = []
    out_codec_args = []
    if fmt == "gif":
        filter_graph = "[0:v]split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5"
        out_codec_args = ["-filter_complex", filter_graph]
        audio_path = None
    else:
        if codec == "auto":
            codec = "vp9" if fmt == "webm" else "h264"
        codec_map = {"h264": "libx264", "h265": "libx265", "vp9": "libvpx-vp9", "prores": "prores_ks"}
        if codec not in codec_map:
            raise ValueError(f"Unknown codec: {codec}")
        vcodec = codec_map[codec]
        out_codec_args = ["-c:v", vcodec]
        if codec in ("h264", "h265"):
            out_codec_args += ["-crf", str(int(crf)), "-preset", "medium"]
        elif codec == "vp9":
            out_codec_args += ["-crf", str(int(crf)), "-b:v", "0"]
        elif codec == "prores":
            out_codec_args += ["-profile:v", "3"]
        out_codec_args += ["-pix_fmt", pix_fmt]
        if pix_fmt == "yuv420p" and (H % 2 or W % 2):
            vfilters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
        if audio_path:
            video_duration = B / float(fps)
            audio_args = [
                "-af", f"apad=whole_dur={video_duration:.9f}",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
            ]
    if vfilters:
        out_codec_args = ["-vf", ",".join(vfilters)] + out_codec_args
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "pipe:0"]
    if audio_path:
        cmd += ["-i", audio_path]
    cmd += out_codec_args + audio_args + ["-r", f"{fps}", out_path]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    start = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames_uint8:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
    except BrokenPipeError as e:
        _, err = proc.communicate()
        raise RuntimeError(f"ffmpeg pipe broke: {err.decode(errors='ignore')}") from e
    _, err = proc.communicate()
    elapsed = time.time() - start
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}):\n{err.decode(errors='ignore')}")
    return elapsed

# ---------------------------------------------------------------------------
# Prompt Relay bridge (kijai/ComfyUI-PromptRelay)
# Cycling stays in PromptRelayCycler; this hands the actual temporal encode and
# model patch to kijai's installed node instead of reimplementing the attention
# math. Pulled from ComfyUI's live node registry so we don't fight custom-node
# import paths or load order.
# ---------------------------------------------------------------------------
def _get_prompt_relay_encode_cls():
    import nodes as _comfy_nodes
    cls = getattr(_comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get("PromptRelayEncode")
    if cls is None:
        raise RuntimeError(
            "PromptRelayEncode not found in ComfyUI's node registry. Install "
            "kijai/ComfyUI-PromptRelay (custom_nodes/ComfyUI-PromptRelay) and restart ComfyUI."
        )
    return cls

def _unwrap_node_output(out):
    # ComfyUI v3 io.NodeOutput stores positional outputs in .args; also handle plain tuples.
    if isinstance(out, (tuple, list)):
        return tuple(out)
    for attr in ("args", "result", "results", "values"):
        v = getattr(out, attr, None)
        if isinstance(v, (tuple, list)):
            return tuple(v)
    try:
        return tuple(out)
    except TypeError:
        raise RuntimeError(f"Unexpected PromptRelayEncode return type: {type(out)!r}")

def _kijai_encode_relay(model, clip, latent, global_prompt, local_prompts, segment_lengths, epsilon):
    """Bridge to kijai PromptRelayEncode.execute -> (patched_model, positive_conditioning)."""
    cls = _get_prompt_relay_encode_cls()
    out = cls.execute(model, clip, latent, global_prompt, local_prompts, segment_lengths, float(epsilon))
    vals = _unwrap_node_output(out)
    if len(vals) < 2:
        raise RuntimeError(f"PromptRelayEncode returned {len(vals)} output(s); expected (model, conditioning).")
    return vals[0], vals[1]

# Availability is verified lazily inside the wrapper (call time, after all custom
# nodes have loaded), so the import-time flag is simply True; the wrapper raises a
# clear error if kijai's node is absent.
_PROMPT_RELAY_AVAILABLE = True
_PROMPT_RELAY_IMPORT_ERROR = None

__all__ = [name for name in dir() if not name.startswith('__')]
