"""Norfmare video editing — all node classes (flattened, flat layout)."""
from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path

from .video_core import (
    MediaSource, Timeline,
    build_timeline, serialize_timeline, parse_markup, serialize_event,
    media_source_from_path, render_timeline,
    silence_markup_from_transcript,
    export_audio, waveform_video,
    extract_audio_wav, read_wav_as_array, array_to_comfy_audio,
    run_whisper, segments_to_json, segments_to_text,
    build_markup, build_chatbot_prompt,
    validate_events, split_renderable,
    build_shorts_prompt, plan_and_write_shorts,
    censor_words_render, resolve_sfx_files, parse_censor_wordlist,
    DEFAULT_CENSOR_WORDS,
)


# ----- from nodes.py -----
import logging
import tempfile
from pathlib import Path


log = logging.getLogger("norfmare_video")
CATEGORY = "Norfmare/Video"


def _work_root() -> Path:
    # ComfyUI exposes folder_paths.get_temp_directory(); fall back to system temp.
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_temp_directory())
    except Exception:
        return Path(tempfile.gettempdir())


class VideoLoaderNorfmare:
    """Probe a video file and return a MediaSource. Loads no frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video_path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("MEDIA_SOURCE",)
    RETURN_NAMES = ("source",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, video_path: str):
        raw = video_path.strip()
        if not raw:
            raise RuntimeError("[VideoLoader] no video selected. Drop a file on the node or type a path.")
        path = Path(raw)
        if not path.exists():
            # Drag-dropped / uploaded files land in ComfyUI's input directory.
            try:
                import folder_paths  # type: ignore

                candidate = Path(folder_paths.get_input_directory()) / raw
                if candidate.exists():
                    path = candidate
            except Exception:
                pass
        if not path.exists():
            raise RuntimeError(f"[VideoLoader] file not found: {path}")
        try:
            return (media_source_from_path(path),)
        except Exception as e:
            raise RuntimeError(f"[VideoLoader] could not probe {path}: {e}") from e


class LoadAudioNorfmare:
    """Probe an audio file and return a MediaSource (audio-only). Loads no data.

    Use this instead of Load Video when you only have audio. Everything
    downstream (transcribe, silence, editor, chatbot edit, cut) works the same;
    finish with Export Audio instead of Export Video.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio_path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("MEDIA_SOURCE",)
    RETURN_NAMES = ("source",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, audio_path: str):
        raw = audio_path.strip()
        if not raw:
            raise RuntimeError("[LoadAudio] no audio selected. Drop a file on the node or type a path.")
        path = Path(raw)
        if not path.exists():
            try:
                import folder_paths  # type: ignore

                candidate = Path(folder_paths.get_input_directory()) / raw
                if candidate.exists():
                    path = candidate
            except Exception:
                pass
        if not path.exists():
            raise RuntimeError(f"[LoadAudio] file not found: {path}")
        try:
            src = media_source_from_path(path)
        except Exception as e:
            raise RuntimeError(f"[LoadAudio] could not probe {path}: {e}") from e
        if not src.has_audio:
            raise RuntimeError(f"[LoadAudio] {path.name} has no audio stream")
        return (src,)


class ExportAudioNorfmare:
    """Write the edited audio (wav or mp3), optionally with a waveform video."""

    FORMATS = ["wav", "mp3"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rendered": ("MEDIA_SOURCE",),
                "output_path": ("STRING", {"default": "output.wav"}),
                "audio_format": (cls.FORMATS, {"default": "wav"}),
                "make_waveform_video": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("audio_path", "video_path")
    FUNCTION = "export"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def export(self, rendered: MediaSource, output_path: str, audio_format: str, make_waveform_video: bool):
        dest = Path(output_path.strip()).with_suffix("." + audio_format)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            export_audio(rendered.path, dest, audio_format)
        except Exception as e:
            raise RuntimeError(f"[ExportAudio] could not write {dest}: {e}") from e
        audio_abs = str(dest.resolve())
        video_abs = ""
        if make_waveform_video:
            vdest = dest.with_suffix(".mp4")
            try:
                waveform_video(rendered.path, vdest)
                video_abs = str(vdest.resolve())
            except Exception as e:
                raise RuntimeError(f"[ExportAudio] audio written, but waveform video failed: {e}") from e
        shown = audio_abs + (("  +  " + video_abs) if video_abs else "")
        return {"ui": {"path": [shown]}, "result": (audio_abs, video_abs)}


class VideoMetadataNorfmare:
    """Human-readable one-line summary of a MediaSource, for debugging."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source": ("MEDIA_SOURCE",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("summary",)
    FUNCTION = "describe"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def describe(self, source: MediaSource):
        return (source.summary(),)


class ParseMarkupNorfmare:
    """Bind markup text to a source, producing an editable Timeline."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "markup_text": ("STRING", {"forceInput": True}),
                "source": ("MEDIA_SOURCE",),
            }
        }

    RETURN_TYPES = ("TIMELINE",)
    RETURN_NAMES = ("timeline",)
    FUNCTION = "parse"
    CATEGORY = CATEGORY

    def parse(self, markup_text: str, source: MediaSource):
        try:
            return (build_timeline(markup_text, source),)
        except Exception as e:
            raise RuntimeError(f"[ParseMarkup] {e}") from e


class SerializeMarkupNorfmare:
    """Turn a Timeline back into editable markup text."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"timeline": ("TIMELINE",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("markup_text",)
    FUNCTION = "serialize"
    CATEGORY = CATEGORY

    def serialize(self, timeline: Timeline):
        return (serialize_timeline(timeline),)


class SilenceFromTranscriptNorfmare:
    """Generate REMOVE markup for transcript gaps over a threshold.

    transcript is expected as a JSON string: a list of {"start","end","text"}
    objects (whisper-style). This matches the norfmare_nodes transcript output;
    pass it through as STRING.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript_json": ("STRING", {"multiline": True, "default": "[]"}),
                "min_silence_s": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 30.0, "step": 0.05}),
                "keep_padding_ms": ("INT", {"default": 150, "min": 0, "max": 2000, "step": 10}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("markup_text",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(self, transcript_json: str, min_silence_s: float, keep_padding_ms: int):
        import json

        try:
            segments = json.loads(transcript_json)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"[SilenceFromTranscript] invalid transcript JSON: {e}") from e
        if not isinstance(segments, list):
            raise RuntimeError("[SilenceFromTranscript] transcript JSON must be a list of segments")
        try:
            return (silence_markup_from_transcript(segments, min_silence_s, keep_padding_ms),)
        except Exception as e:
            raise RuntimeError(f"[SilenceFromTranscript] {e}") from e


class ApplyMarkupNorfmare:
    """Render a Timeline's cuts/removals/reorders to a new video file."""

    CUT_MODES = ["keyframe_snap", "full_reencode", "hybrid"]
    ENCODERS = ["libx264", "h264_nvenc"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "timeline": ("TIMELINE",),
                "cut_mode": (cls.CUT_MODES, {"default": "full_reencode"}),
                "encoder": (cls.ENCODERS, {"default": "libx264"}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 51, "step": 1}),
            }
        }

    RETURN_TYPES = ("MEDIA_SOURCE",)
    RETURN_NAMES = ("rendered",)
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(self, timeline: Timeline, cut_mode: str, encoder: str, crf: int):
        try:
            result = render_timeline(
                timeline, _work_root(), cut_mode=cut_mode, encoder=encoder, crf=crf
            )
            return (result,)
        except Exception as e:
            raise RuntimeError(f"[ApplyMarkup] {e}") from e


class ExportVideoNorfmare:
    """Copy a rendered MediaSource to a user-specified output path."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rendered": ("MEDIA_SOURCE",),
                "output_path": ("STRING", {"default": "output.mp4"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "export"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def export(self, rendered: MediaSource, output_path: str):
        import shutil

        dest = Path(output_path.strip())
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(rendered.path, dest)
        except Exception as e:
            raise RuntimeError(f"[ExportVideo] could not write {dest}: {e}") from e
        abs_path = str(dest.resolve())
        # Surface the path in the node UI (JS shows it) and as the string output.
        return {"ui": {"path": [abs_path]}, "result": (abs_path,)}

# ----- from transcribe_nodes.py -----
import tempfile
import uuid
from pathlib import Path


CATEGORY = "Norfmare/Video"


def _tmp() -> Path:
    try:
        import folder_paths  # type: ignore

        base = Path(folder_paths.get_temp_directory())
    except Exception:
        base = Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    return base


class ExtractAudioNorfmare:
    """Pull the audio track out of a loaded video as ComfyUI AUDIO.

    Wire the AUDIO output into your existing transcribe node (or any node
    that takes AUDIO). No DaVinci export needed.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ("MEDIA_SOURCE",),
                "sample_rate": ("INT", {"default": 16000, "min": 8000, "max": 48000, "step": 1000}),
                "mono": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "wav_path")
    FUNCTION = "extract"
    CATEGORY = CATEGORY

    def extract(self, source: MediaSource, sample_rate: int, mono: bool):
        if not source.has_audio:
            raise RuntimeError("[ExtractAudioNorfmare] source has no audio track")
        out = _tmp() / f"norfmare_audio_{uuid.uuid4().hex[:8]}.wav"
        try:
            extract_audio_wav(source.path, out, sample_rate=sample_rate, mono=mono)
            data, sr = read_wav_as_array(out)
            audio = array_to_comfy_audio(data, sr)
        except Exception as e:
            raise RuntimeError(f"[ExtractAudioNorfmare] {e}") from e
        return (audio, str(out))


class TranscribeVideoNorfmare:
    """Extract audio + transcribe with faster-whisper in one node.

    Outputs transcript JSON (for Silence From Transcript / reorder) and a
    readable timecoded text. Needs faster-whisper installed (you already
    have it). First run downloads the model.
    """

    MODELS = ["large-v3", "large-v2", "medium", "small", "base", "tiny"]
    DEVICES = ["cuda", "cpu"]
    COMPUTE = ["float16", "int8_float16", "int8", "float32"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ("MEDIA_SOURCE",),
                "model_size": (cls.MODELS, {"default": "large-v3"}),
                "device": (cls.DEVICES, {"default": "cuda"}),
                "compute_type": (cls.COMPUTE, {"default": "float16"}),
            },
            "optional": {
                "language": ("STRING", {"default": ""}),
                "word_timestamps": ("BOOLEAN", {"default": False}),
                # appended AFTER the original widgets so older saved graphs
                # keep their value alignment (same convention as ShortsBuild).
                "vad_filter": ("BOOLEAN", {"default": True}),
                "condition_on_previous_text": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("transcript_json", "transcript_text")
    FUNCTION = "transcribe"
    CATEGORY = CATEGORY

    def transcribe(
        self,
        source: MediaSource,
        model_size: str,
        device: str,
        compute_type: str,
        language: str = "",
        word_timestamps: bool = False,
        vad_filter: bool = True,
        condition_on_previous_text: bool = False,
    ):
        if not source.has_audio:
            raise RuntimeError("[TranscribeVideoNorfmare] source has no audio track")
        wav = _tmp() / f"norfmare_tx_{uuid.uuid4().hex[:8]}.wav"
        try:
            extract_audio_wav(source.path, wav, sample_rate=16000, mono=True)
            segments = run_whisper(
                wav,
                model_size=model_size,
                device=device,
                compute_type=compute_type,
                language=language or None,
                word_timestamps=word_timestamps,
                vad_filter=vad_filter,
                condition_on_previous_text=condition_on_previous_text,
            )
        except Exception as e:
            raise RuntimeError(f"[TranscribeVideoNorfmare] {e}") from e
        return (segments_to_json(segments), segments_to_text(segments))

# ----- from editor_node.py -----
CATEGORY = "Norfmare/Video"


class TranscriptEditorNorfmare:
    """Search + click-to-remove transcript editor. Outputs markup_text.

    Replaces the Silence + Show Text + Text String chain with one node.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript_json": ("STRING", {"forceInput": True}),
                # JS hides this textarea and writes the removal blob into it.
                "edits_json": ("STRING", {"multiline": True, "default": '{"removed": []}'}),
                "auto_remove_silence": ("BOOLEAN", {"default": True}),
                "min_silence_s": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 30.0, "step": 0.05}),
                "keep_padding_ms": ("INT", {"default": 150, "min": 0, "max": 2000, "step": 10}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("markup_text",)
    FUNCTION = "edit"
    CATEGORY = CATEGORY

    def edit(self, transcript_json, edits_json, auto_remove_silence, min_silence_s, keep_padding_ms):
        try:
            markup = build_markup(
                transcript_json,
                edits_json,
                auto_remove_silence=auto_remove_silence,
                min_silence_s=min_silence_s,
                keep_padding_ms=keep_padding_ms,
            )
        except Exception as e:
            raise RuntimeError(f"[TranscriptEditorNorfmare] {e}") from e
        # Hand the transcript (and current edits) to the JS widget for rendering.
        return {"ui": {"transcript": [transcript_json], "edits": [edits_json]}, "result": (markup,)}

# ----- from chatbot_nodes.py -----
import json


CATEGORY = "Norfmare/Video"


class ChatbotPromptNorfmare:
    """Generate the instruction prompt (spec + transcript) for any chatbot."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"transcript_json": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("chatbot_prompt",)
    FUNCTION = "build"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def build(self, transcript_json):
        try:
            prompt = build_chatbot_prompt(transcript_json)
        except Exception as e:
            raise RuntimeError(f"[ChatbotPromptNorfmare] {e}") from e
        # also surface to the UI so a Show Text isn't strictly required
        return {"ui": {"text": [prompt]}, "result": (prompt,)}


class ChatbotEditNorfmare:
    """Validate chatbot markup against the real video, output clean markup.

    Optionally merge with extra_markup (e.g. from the Transcript Editor) so
    manual clicks and chatbot edits combine.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "markup_text": ("STRING", {"multiline": True, "default": "# paste the chatbot's markup here\n"}),
                "source": ("MEDIA_SOURCE",),
            },
            "optional": {
                "transcript_json": ("STRING", {"forceInput": True}),
                "extra_markup": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("markup_text",)
    FUNCTION = "validate"
    CATEGORY = CATEGORY

    def validate(self, markup_text, source: MediaSource, transcript_json="", extra_markup=""):
        combined = markup_text
        if extra_markup and extra_markup.strip():
            combined = extra_markup.rstrip() + "\n" + markup_text

        # 1. syntax parse (raises with line number on malformed lines)
        try:
            events = parse_markup(combined)
        except Exception as e:
            raise RuntimeError(f"[ChatbotEditNorfmare] markup syntax error: {e}") from e

        # 2. semantic validation against the real video
        seg_count = None
        if transcript_json and transcript_json.strip():
            try:
                seg_count = len(json.loads(transcript_json))
            except json.JSONDecodeError:
                seg_count = None

        errors, warnings = validate_events(events, source.duration_s, seg_count)
        if errors:
            msg = "\n".join("  - " + e for e in errors)
            raise RuntimeError(
                "[ChatbotEditNorfmare] the markup has problems — fix these and "
                "re-paste (you can paste this list back to the chatbot):\n" + msg
            )

        # 3. drop events the engine can't render yet (forward-compatible)
        renderable, skipped = split_renderable(events)

        header_bits = []
        if skipped:
            header_bits.append(
                f"# note: {len(skipped)} effect line(s) skipped (not rendered yet): "
                + ", ".join(sorted({e.type.value for e in skipped}))
            )
        for w in warnings:
            header_bits.append("# " + w)

        body = "\n".join(serialize_event(e) for e in renderable)
        out = ("\n".join(header_bits) + "\n" if header_bits else "") + body + "\n"
        return (out,)


# ----- censor node -----
class CensorWordsNorfmare:
    """Bleep curse words with a sound effect (fart, honk, whatever).

    Scans the word-level transcript for wordlist matches, mutes the original
    audio during each hit and plays a sound effect over it. Video is stream-
    copied and nothing is cut, so the duration and every downstream timecode
    stay exactly as they were — safe to feed into Chatbot Edit / Parse Markup.

    Wire: Load Video -> source, Transcribe (word_timestamps ON) ->
    transcript_json, then feed 'censored' downstream instead of the raw
    loader output. Ctrl+B bypasses the node when you don't want censoring.

    sfx_path takes one audio file, or a folder of them — a folder means a
    random pick per word (sfx_seed rerolls which sound lands where).
    """

    SFX_FITS = ["natural", "trim_to_word"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ("MEDIA_SOURCE",),
                "transcript_json": ("STRING", {"forceInput": True}),
                "wordlist": ("STRING", {"multiline": True, "default": DEFAULT_CENSOR_WORDS}),
                "sfx_path": ("STRING", {"default": ""}),
                "sfx_volume": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 4.0, "step": 0.05}),
                "duck_original": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "pad_ms": ("INT", {"default": 60, "min": 0, "max": 500, "step": 10}),
                "sfx_fit": (cls.SFX_FITS, {"default": "natural"}),
                "sfx_seed": ("INT", {"default": 0, "min": 0, "max": 2147483647}),
            }
        }

    RETURN_TYPES = ("MEDIA_SOURCE", "STRING")
    RETURN_NAMES = ("censored", "report")
    FUNCTION = "censor"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def censor(self, source: MediaSource, transcript_json, wordlist, sfx_path,
               sfx_volume, duck_original, pad_ms, sfx_fit, sfx_seed):
        if not source.has_audio:
            raise RuntimeError("[CensorWords] source has no audio track")
        try:
            segments = json.loads(transcript_json or "[]")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"[CensorWords] invalid transcript JSON: {e}") from e
        if not isinstance(segments, list):
            raise RuntimeError("[CensorWords] transcript JSON must be a list of segments")

        stems = parse_censor_wordlist(wordlist)
        if not stems:
            report = "# censor: wordlist is empty — nothing to do, audio passed through"
            return {"ui": {"text": [report]}, "result": (source, report)}

        raw = sfx_path.strip()
        if not raw:
            raise RuntimeError(
                "[CensorWords] sfx_path is empty. Point it at a sound file "
                "(e.g. fart.wav) or a folder of sounds to pick from randomly."
            )
        p = Path(raw)
        if not p.exists():
            # Drag-dropped / uploaded files land in ComfyUI's input directory.
            try:
                import folder_paths  # type: ignore

                candidate = Path(folder_paths.get_input_directory()) / raw
                if candidate.exists():
                    p = candidate
            except Exception:
                pass
        try:
            sfx_files = resolve_sfx_files(p)
        except Exception as e:
            raise RuntimeError(f"[CensorWords] {e}") from e

        try:
            censored, report = censor_words_render(
                source, segments, stems, sfx_files, _work_root(),
                sfx_volume=sfx_volume, duck_original=duck_original,
                pad_ms=pad_ms, sfx_fit=sfx_fit, seed=sfx_seed,
            )
        except Exception as e:
            raise RuntimeError(f"[CensorWords] {e}") from e
        return {"ui": {"text": [report]}, "result": (censored, report)}

# ----- from shorts_nodes.py -----
import json
from pathlib import Path


CATEGORY = "Norfmare/Video"


class ShortsPromptNorfmare:
    """Build the shorts-finder prompt (spec + transcript) for any chatbot."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript_json": ("STRING", {"forceInput": True}),
                "min_seconds": ("FLOAT", {"default": 15.0, "min": 3.0, "max": 600.0, "step": 1.0}),
                "max_seconds": ("FLOAT", {"default": 180.0, "min": 5.0, "max": 600.0, "step": 1.0}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("shorts_prompt",)
    FUNCTION = "build"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def build(self, transcript_json, min_seconds, max_seconds):
        try:
            prompt = build_shorts_prompt(transcript_json, min_seconds, max_seconds)
        except Exception as e:
            raise RuntimeError(f"[ShortsPrompt] {e}") from e
        return {"ui": {"text": [prompt]}, "result": (prompt,)}


def _sb_as_int(v, default):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _sb_as_float(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _sb_as_choice(v, allowed, default):
    return v if v in allowed else default


class ShortsBuildNorfmare:
    """Snap the chatbot's SHORT picks to clean boundaries and write captions."""

    POSITIONS = ["bottom", "center", "top"]
    CAPTION_MODES = ["segment", "word"]
    CUT_MODES = ["full_reencode", "keyframe_snap"]
    ENCODERS = ["libx264", "h264_nvenc"]

    # Resolution the .ass is authored in. MUST match the frame you apply the
    # caption to in DaVinci (reframe first, then attach the caption).
    CAPTION_RES = [
        "9:16 vertical (1080x1920)",
        "1:1 square (1080x1080)",
        "4:5 portrait (1080x1350)",
        "16:9 landscape (1920x1080)",
    ]
    CAPTION_RES_MAP = {
        "9:16 vertical (1080x1920)": (1080, 1920),
        "1:1 square (1080x1080)": (1080, 1080),
        "4:5 portrait (1080x1350)": (1080, 1350),
        "16:9 landscape (1920x1080)": (1920, 1080),
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shorts_markup": ("STRING", {"multiline": True, "default": "# paste the chatbot's SHORT lines here\n"}),
                "source": ("MEDIA_SOURCE",),
                "transcript_json": ("STRING", {"forceInput": True}),
                "output_dir": ("STRING", {"default": "shorts_out"}),
                "min_seconds": ("FLOAT", {"default": 15.0, "min": 3.0, "max": 600.0, "step": 1.0}),
                "max_seconds": ("FLOAT", {"default": 180.0, "min": 5.0, "max": 600.0, "step": 1.0}),
                "render_clips": ("BOOLEAN", {"default": True}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 51, "step": 1}),
                "caption_mode": (cls.CAPTION_MODES, {"default": "segment"}),
                "font_name": ("STRING", {"default": "Arial"}),
                "font_size": ("INT", {"default": 96, "min": 12, "max": 400, "step": 2}),
                "primary_color": ("STRING", {"default": "#FFFFFF"}),
                "outline_color": ("STRING", {"default": "#000000"}),
                "outline_width": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.5}),
                "position": (cls.POSITIONS, {"default": "bottom"}),
                "margin_v": ("INT", {"default": 220, "min": 0, "max": 1800, "step": 10}),
                # cut_mode / encoder are intentionally LAST: they were added after
                # the styling widgets, so appending them keeps older saved graphs
                # (which predate them) aligned instead of shifting every value.
                "cut_mode": (cls.CUT_MODES, {"default": "full_reencode"}),
                "encoder": (cls.ENCODERS, {"default": "libx264"}),
                # write_captions appended last for the same reason: keeps older
                # saved graphs aligned instead of shifting every value.
                "write_captions": ("BOOLEAN", {"default": True}),
                # caption_res sets the .ass canvas; margin_h_pct is the side safe-area
                # (percent of width on EACH side) so text wraps before the edge.
                "caption_res": (cls.CAPTION_RES, {"default": "9:16 vertical (1080x1920)"}),
                "margin_h_pct": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 40.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("summary", "output_dir")
    FUNCTION = "build"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def build(self, shorts_markup, source: MediaSource, transcript_json, output_dir,
              min_seconds, max_seconds, render_clips, cut_mode, encoder, crf,
              caption_mode, font_name, font_size, primary_color, outline_color,
              outline_width, position, margin_v, write_captions=True,
              caption_res="9:16 vertical (1080x1920)", margin_h_pct=8.0):
        # Guard against widget/value desync (e.g. a stale saved graph mapping a
        # string into an INT slot). Coerce to safe types; fall back to defaults
        # and note it rather than crashing on int("Arial") and friends.
        _fixed = []
        _crf = _sb_as_int(crf, 18)
        if _crf != crf: _fixed.append("crf")
        crf = _crf
        _fs = _sb_as_int(font_size, 96)
        if _fs != font_size: _fixed.append("font_size")
        font_size = _fs
        _mv = _sb_as_int(margin_v, 220)
        if _mv != margin_v: _fixed.append("margin_v")
        margin_v = _mv
        min_seconds = _sb_as_float(min_seconds, 15.0)
        max_seconds = _sb_as_float(max_seconds, 180.0)
        outline_width = _sb_as_float(outline_width, 4.0)
        cut_mode = _sb_as_choice(cut_mode, self.CUT_MODES, "full_reencode")
        encoder = _sb_as_choice(encoder, self.ENCODERS, "libx264")
        caption_mode = _sb_as_choice(caption_mode, self.CAPTION_MODES, "segment")
        position = _sb_as_choice(position, self.POSITIONS, "bottom")
        font_name = str(font_name) if str(font_name).strip() else "Arial"
        write_captions = bool(write_captions)
        caption_res = _sb_as_choice(caption_res, self.CAPTION_RES, "9:16 vertical (1080x1920)")
        margin_h_pct = _sb_as_float(margin_h_pct, 8.0)
        res_x, res_y = self.CAPTION_RES_MAP.get(caption_res, (1080, 1920))
        # percent-per-side -> pixels in the .ass canvas; clamp so L+R can't eat
        # the whole width (leave at least 10% for text).
        margin_h_pct = max(0.0, min(margin_h_pct, 45.0))
        margin_h = int(round(res_x * margin_h_pct / 100.0))
        if _fixed:
            log.warning(
                "[ShortsBuild] widget values looked out of place (%s) and were "
                "reset to defaults. Recreate the node (right-click > Fix node "
                "(recreate)) and re-save the workflow to clear this for good.",
                ", ".join(_fixed),
            )
        try:
            segments = json.loads(transcript_json or "[]")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"[ShortsBuild] invalid transcript JSON: {e}") from e
        if caption_mode == "word" and not any(isinstance(s, dict) and s.get("words") for s in segments):
            caption_mode = "segment"

        style = {
            "font_name": font_name, "font_size": font_size,
            "primary_color": primary_color, "outline_color": outline_color,
            "outline_width": outline_width, "position": position, "margin_v": margin_v,
            "play_res_x": res_x, "play_res_y": res_y, "margin_h": margin_h,
        }
        out_dir = Path(output_dir.strip() or "shorts_out")
        try:
            summary, _records = plan_and_write_shorts(
                shorts_markup, segments, source.duration_s, out_dir, style,
                min_s=min_seconds, max_s=max_seconds, caption_mode=caption_mode,
                write_captions=write_captions,
                source_path=source.path, has_video=source.has_video,
                render_clips=render_clips, cut_mode=cut_mode, encoder=encoder, crf=crf,
            )
        except Exception as e:
            raise RuntimeError(f"[ShortsBuild] {e}") from e
        return {"ui": {"text": [summary]}, "result": (summary, str(out_dir.resolve()))}


# ======================= registration =======================
NODE_CLASS_MAPPINGS = {
    "VideoLoaderNorfmare": VideoLoaderNorfmare,
    "LoadAudioNorfmare": LoadAudioNorfmare,
    "VideoMetadataNorfmare": VideoMetadataNorfmare,
    "ExtractAudioNorfmare": ExtractAudioNorfmare,
    "TranscribeVideoNorfmare": TranscribeVideoNorfmare,
    "TranscriptEditorNorfmare": TranscriptEditorNorfmare,
    "ChatbotPromptNorfmare": ChatbotPromptNorfmare,
    "ChatbotEditNorfmare": ChatbotEditNorfmare,
    "CensorWordsNorfmare": CensorWordsNorfmare,
    "SilenceFromTranscriptNorfmare": SilenceFromTranscriptNorfmare,
    "ParseMarkupNorfmare": ParseMarkupNorfmare,
    "SerializeMarkupNorfmare": SerializeMarkupNorfmare,
    "ApplyMarkupNorfmare": ApplyMarkupNorfmare,
    "ExportVideoNorfmare": ExportVideoNorfmare,
    "ExportAudioNorfmare": ExportAudioNorfmare,
    "ShortsPromptNorfmare": ShortsPromptNorfmare,
    "ShortsBuildNorfmare": ShortsBuildNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoLoaderNorfmare": "Load Video (Norfmare)",
    "LoadAudioNorfmare": "Load Audio (Norfmare)",
    "VideoMetadataNorfmare": "Video Metadata (Norfmare)",
    "ExtractAudioNorfmare": "Extract Audio (Norfmare)",
    "TranscribeVideoNorfmare": "Transcribe Video (Norfmare)",
    "TranscriptEditorNorfmare": "Transcript Editor (Norfmare)",
    "ChatbotPromptNorfmare": "Chatbot Prompt (Norfmare)",
    "ChatbotEditNorfmare": "Chatbot Edit (Norfmare)",
    "CensorWordsNorfmare": "Censor Words (Norfmare)",
    "SilenceFromTranscriptNorfmare": "Silence From Transcript (Norfmare)",
    "ParseMarkupNorfmare": "Parse Markup (Norfmare)",
    "SerializeMarkupNorfmare": "Serialize Markup (Norfmare)",
    "ApplyMarkupNorfmare": "Apply Markup (Norfmare)",
    "ExportVideoNorfmare": "Export Video (Norfmare)",
    "ExportAudioNorfmare": "Export Audio (Norfmare)",
    "ShortsPromptNorfmare": "Shorts Prompt (Norfmare)",
    "ShortsBuildNorfmare": "Shorts Build (Norfmare)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
