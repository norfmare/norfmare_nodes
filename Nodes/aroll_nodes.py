"""
norfmare_aroll.nodes
====================
ComfyUI node wrappers for the A-roll talking-head compositor.

Everything runs inside ComfyUI. The only external binaries are Rhubarb (driven
by one node) and ffmpeg (used by the compositor to mux) - both are invoked by
nodes, so from the graph's point of view it all happens in ComfyUI.

Asset convention (load from folders so ALPHA is preserved):
  Pose library folder : one PNG per pose, pose_id = filename stem.
                        optional sidecar  <stem>.json  with an anchor dict.
  Mouth set folder    : files named A.png B.png C.png D.png E.png F.png
                        (+ optional G H X). Case-insensitive.
"""

import os
import json
import glob

import numpy as np

from . import aroll_core as core

try:
    import torch
    _HAS_TORCH = True
except Exception:                       # pragma: no cover
    _HAS_TORCH = False

try:
    import folder_paths
    _OUT_DIR = folder_paths.get_output_directory()
except Exception:                       # pragma: no cover
    _OUT_DIR = os.path.abspath("./output")

CAT = "Norfmare/A-Roll"
PREVIEW_CAP = 240                       # max frames returned as an IMAGE preview


# ---------------------------------------------------------------- helpers ----
def _hex_to_rgb(s, default=(0.0, 0.0, 0.0)):
    s = (s or "").strip().lstrip("#")
    if len(s) != 6:
        return default
    try:
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return default


def _audio_to_wav(audio, path):
    """ComfyUI AUDIO dict -> 16-bit mono wav. Returns (path, sr, duration_s)."""
    wf = audio["waveform"]              # torch [B, C, N]
    sr = int(audio["sample_rate"])
    mono = wf[0].mean(dim=0).detach().cpu().numpy().astype(np.float32)
    core.write_wav_mono(path, mono, sr)
    return path, sr, len(mono) / float(sr)


def _frames_to_image(frames):
    """list of rgb float [H,W,3] -> ComfyUI IMAGE tensor [B,H,W,3]."""
    arr = np.stack(frames, axis=0).astype(np.float32)
    return torch.from_numpy(arr)


def _liveliness_to_hold(L):
    L = float(max(0.0, min(1.0, L)))
    return {
        "breath_amp": 5.0 * L, "breath_hz": 0.25,
        "sway_amp": 4.0 * L,  "sway_hz": 0.10,
        "rot_amp": 0.7 * L,   "rot_hz": 0.08,
        "zoom_base": 1.0 + 0.02 * L, "zoom_amp": 0.012 * L, "zoom_hz": 0.06,
    }


# ====================================================================== #
#  1. Rhubarb lip-sync -> mouth cues                                     #
# ====================================================================== #
class NFV_RhubarbLipSync:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "rhubarb_binary": ("STRING", {"default": "rhubarb"}),
                "recognizer": (["phonetic", "pocketSphinx"],),
                "extended_shapes": ("STRING", {"default": "GHX"}),
            },
            "optional": {
                "dialog_text": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("NFV_MOUTHCUES", "STRING")
    RETURN_NAMES = ("mouth_cues", "info")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, audio, rhubarb_binary, recognizer, extended_shapes,
            dialog_text=""):
        tmp = os.path.join(_OUT_DIR, "_nfv_rhubarb_in.wav")
        _audio_to_wav(audio, tmp)
        cues = core.run_rhubarb(
            tmp, binary=rhubarb_binary, recognizer=recognizer,
            extended_shapes=extended_shapes.strip() or None,
            dialog_text=(dialog_text.strip() or None))
        shapes = sorted({c["value"] for c in cues})
        info = "%d cues, shapes used: %s (recognizer=%s)" % (
            len(cues), "".join(shapes), recognizer)
        return (cues, info)


class NFV_LoadMouthCuesJSON:
    """Fallback: run Rhubarb yourself, load its JSON here."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"json_path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("NFV_MOUTHCUES",)
    RETURN_NAMES = ("mouth_cues",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, json_path):
        return (core.load_cues_json(json_path),)


# ====================================================================== #
#  2. Load mouth-shape set                                               #
# ====================================================================== #
class NFV_LoadMouthSet:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("NFV_MOUTHSET", "STRING")
    RETURN_NAMES = ("mouth_set", "info")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, folder):
        if not os.path.isdir(folder):
            raise FileNotFoundError("Mouth set folder not found: %r" % folder)
        out = {}
        for p in glob.glob(os.path.join(folder, "*")):
            stem = os.path.splitext(os.path.basename(p))[0].strip().upper()
            if stem in list("ABCDEFGHX"):
                out[stem] = core.load_rgba(p)
        if not out:
            raise ValueError("No mouth shapes (A..F/X) found in %r" % folder)
        return (out, "loaded shapes: " + "".join(sorted(out.keys())))


# ====================================================================== #
#  3. Load pose library (+ auto-anchor)                                  #
# ====================================================================== #
class NFV_LoadPoseLibrary:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"default": ""}),
                "anchor_mode": (["sidecar_or_blob", "sidecar_or_face",
                                 "blob", "face", "sidecar_only"],),
            },
            "optional": {
                "blob_dark_thresh": ("FLOAT", {"default": 0.30, "min": 0.0,
                                               "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("NFV_POSELIB", "STRING")
    RETURN_NAMES = ("pose_lib", "info")
    FUNCTION = "run"
    CATEGORY = CAT

    def _anchor(self, rgba, mode, thresh, sidecar):
        if sidecar is not None and mode != "blob" and mode != "face":
            return sidecar
        if mode in ("blob", "sidecar_or_blob"):
            a = core.detect_anchor_blob(rgba, dark_thresh=thresh)
            if a:
                return a
        if mode in ("face", "sidecar_or_face"):
            a = core.detect_anchor_face(rgba)
            if a:
                return a
        return sidecar  # may be None -> caller decides

    def run(self, folder, anchor_mode, blob_dark_thresh=0.30):
        if not os.path.isdir(folder):
            raise FileNotFoundError("Pose folder not found: %r" % folder)
        lib, missing = {}, []
        for p in sorted(glob.glob(os.path.join(folder, "*"))):
            ext = os.path.splitext(p)[1].lower()
            if ext not in (".png", ".webp", ".tga"):
                continue
            stem = os.path.splitext(os.path.basename(p))[0]
            rgba = core.load_rgba(p)
            side = None
            sj = os.path.join(folder, stem + ".json")
            if os.path.isfile(sj):
                with open(sj, "r", encoding="utf-8") as f:
                    side = json.load(f)
            anchor = self._anchor(rgba, anchor_mode, blob_dark_thresh, side)
            if anchor is None:
                missing.append(stem)
                anchor = {"x": 0.5, "y": 0.62, "scale": 0.12, "angle": 0.0}
            lib[stem] = {"rgba": rgba, "anchor": anchor}
        if not lib:
            raise ValueError("No pose images found in %r" % folder)
        info = "%d poses: %s" % (len(lib), ", ".join(lib.keys()))
        if missing:
            info += " | NO ANCHOR (using fallback) for: " + ", ".join(missing)
        return (lib, info)


# ====================================================================== #
#  4. Auto pose timeline (no LLM, deterministic)                         #
# ====================================================================== #
class NFV_AutoPoseTimeline:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "pose_lib": ("NFV_POSELIB",),
                "silence_db": ("FLOAT", {"default": -34.0, "min": -80.0,
                                         "max": -5.0, "step": 1.0}),
                "min_silence": ("FLOAT", {"default": 0.18, "min": 0.05,
                                          "max": 2.0, "step": 0.01}),
                "min_hold": ("FLOAT", {"default": 1.4, "min": 0.3,
                                       "max": 10.0, "step": 0.1}),
                "max_hold": ("FLOAT", {"default": 6.0, "min": 1.0,
                                       "max": 30.0, "step": 0.5}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
        }

    RETURN_TYPES = ("NFV_POSETIMELINE", "STRING")
    RETURN_NAMES = ("timeline", "info")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, audio, pose_lib, silence_db, min_silence,
            min_hold, max_hold, seed):
        tmp = os.path.join(_OUT_DIR, "_nfv_timeline_in.wav")
        _, sr, dur = _audio_to_wav(audio, tmp)
        samples, sr = core.read_wav_mono(tmp)
        cuts = core.find_cut_times(samples, sr, silence_db=silence_db,
                                   min_silence=min_silence)
        tl = core.build_pose_timeline(dur, cuts, list(pose_lib.keys()),
                                      min_hold=min_hold, max_hold=max_hold,
                                      seed=seed)
        info = "%d pose segments from %d pauses (%.1fs)" % (
            len(tl), len(cuts), dur)
        return (tl, info)


class NFV_PoseTimelineFromJSON:
    """Drop-in slot for an LLM/hand-authored timeline (the upgrade path)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"json_path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("NFV_POSETIMELINE",)
    RETURN_NAMES = ("timeline",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tl = data["timeline"] if isinstance(data, dict) else data
        return ([{"start": float(s["start"]), "end": float(s["end"]),
                  "pose_id": str(s["pose_id"])} for s in tl],)


# ====================================================================== #
#  5. The compositor  -> mp4 + preview                                   #
# ====================================================================== #
class NFV_TalkingHeadCompositor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_lib": ("NFV_POSELIB",),
                "mouth_set": ("NFV_MOUTHSET",),
                "timeline": ("NFV_POSETIMELINE",),
                "mouth_cues": ("NFV_MOUTHCUES",),
                "width": ("INT", {"default": 1080, "min": 64, "max": 8192}),
                "height": ("INT", {"default": 1920, "min": 64, "max": 8192}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 60}),
                "liveliness": ("FLOAT", {"default": 0.4, "min": 0.0,
                                         "max": 1.0, "step": 0.05}),
                "bg_hex": ("STRING", {"default": "#0a0a12"}),
                "pose_fit": (["cover", "contain"],),
                "filename": ("STRING", {"default": "aroll"}),
                "mux_mp4": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "rest_shape": ("STRING", {"default": "X"}),
                "wobble": ("BOOLEAN", {"default": True}),
                "wobble_amount": ("FLOAT", {"default": 0.5, "min": 0.0,
                                            "max": 1.0, "step": 0.05}),
                "swish": ("BOOLEAN", {"default": True}),
                "swish_wav": ("STRING", {"default": ""}),
                "swish_gain": ("FLOAT", {"default": 0.6, "min": 0.0,
                                         "max": 2.0, "step": 0.05}),
                "blink_png": ("STRING", {"default": ""}),
                "blink_x": ("FLOAT", {"default": 0.5, "step": 0.01}),
                "blink_y": ("FLOAT", {"default": 0.45, "step": 0.01}),
                "blink_scale": ("FLOAT", {"default": 0.25, "step": 0.01}),
                "blink_interval": ("FLOAT", {"default": 4.0, "step": 0.5}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("preview", "video_path", "info")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, pose_lib, mouth_set, timeline, mouth_cues, width, height,
            fps, liveliness, bg_hex, pose_fit, filename, mux_mp4,
            audio=None, rest_shape="X", wobble=True, wobble_amount=0.5,
            swish=True, swish_wav="", swish_gain=0.6, blink_png="",
            blink_x=0.5, blink_y=0.45, blink_scale=0.25, blink_interval=4.0):

        run_dir = os.path.join(_OUT_DIR, "nfv_aroll_%s" % filename)
        frames_dir = os.path.join(run_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        for old in glob.glob(os.path.join(frames_dir, "frame_*.png")):
            os.remove(old)

        # duration: lock to audio if present, else timeline/cues
        duration = None
        audio_wav = None
        audio_sr = 44100
        if audio is not None:
            audio_wav = os.path.join(run_dir, "audio.wav")
            _, audio_sr, duration = _audio_to_wav(audio, audio_wav)

        blink = None
        if blink_png and os.path.isfile(blink_png):
            blink = {"rgba": core.load_rgba(blink_png),
                     "anchor": {"x": blink_x, "y": blink_y,
                                "scale": blink_scale, "angle": 0.0},
                     "interval": blink_interval, "dur": 0.12}

        hold = _liveliness_to_hold(liveliness)
        bg = _hex_to_rgb(bg_hex)
        wob = None
        if wobble and wobble_amount > 0.0:
            A = float(wobble_amount)
            wob = {"amp": 8.0 * A, "zoom": 0.06 * A, "shift": 10.0 * A,
                   "freq": 7.0, "decay": 9.0, "dur": 0.45}

        preview, n = [], 0
        for idx, rgb in core.render_frames(
                pose_lib, mouth_set, timeline, mouth_cues, fps, width, height,
                duration=duration, bg=bg, rest_shape=rest_shape,
                hold_params=hold, blink=blink, pose_fit=pose_fit, wobble=wob):
            core.save_rgb(os.path.join(frames_dir, "frame_%06d.png" % idx), rgb)
            if len(preview) < PREVIEW_CAP:
                preview.append(rgb)
            n += 1

        # build the audio track: voice (if any) + swish on each pose change
        audio_for_mux = audio_wav
        cut_times = sorted(s["start"] for s in timeline if s["start"] > 1e-6)
        if swish and cut_times:
            vid_dur = n / float(fps)
            if swish_wav and os.path.isfile(swish_wav):
                sw, sw_sr = core.read_wav_mono(swish_wav)
                sw = core.resample_linear(sw, sw_sr, audio_sr)
            else:
                sw = core.synth_swish(audio_sr)
            sfx = core.build_sfx_track(cut_times, sw, audio_sr, vid_dur,
                                       gain=swish_gain)
            if audio_wav is not None:
                voice, v_sr = core.read_wav_mono(audio_wav)
                mixed = core.mix_tracks(voice, v_sr, sfx, audio_sr)
                audio_for_mux = os.path.join(run_dir, "audio_mixed.wav")
                core.write_wav_mono(audio_for_mux, mixed, v_sr)
            else:
                audio_for_mux = os.path.join(run_dir, "audio_sfx.wav")
                core.write_wav_mono(audio_for_mux, sfx, audio_sr)

        video_path = ""
        if mux_mp4:
            video_path = os.path.join(run_dir, "%s.mp4" % filename)
            core.mux_ffmpeg(frames_dir, video_path, fps,
                            audio_path=audio_for_mux)

        info = "%d frames @ %dfps -> %s" % (
            n, fps, video_path or frames_dir)
        if not preview:
            preview = [np.zeros((height, width, 3), np.float32)]
        return (_frames_to_image(preview), video_path, info)


NODE_CLASS_MAPPINGS = {
    "NFV_RhubarbLipSync": NFV_RhubarbLipSync,
    "NFV_LoadMouthCuesJSON": NFV_LoadMouthCuesJSON,
    "NFV_LoadMouthSet": NFV_LoadMouthSet,
    "NFV_LoadPoseLibrary": NFV_LoadPoseLibrary,
    "NFV_AutoPoseTimeline": NFV_AutoPoseTimeline,
    "NFV_PoseTimelineFromJSON": NFV_PoseTimelineFromJSON,
    "NFV_TalkingHeadCompositor": NFV_TalkingHeadCompositor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NFV_RhubarbLipSync": "Rhubarb Lip Sync · Norfmare",
    "NFV_LoadMouthCuesJSON": "Load Mouth Cues JSON · Norfmare",
    "NFV_LoadMouthSet": "Load Mouth Set · Norfmare",
    "NFV_LoadPoseLibrary": "Load Pose Library · Norfmare",
    "NFV_AutoPoseTimeline": "Auto Pose Timeline · Norfmare",
    "NFV_PoseTimelineFromJSON": "Pose Timeline JSON/LLM · Norfmare",
    "NFV_TalkingHeadCompositor": "Talking Head Compositor · Norfmare",
}
