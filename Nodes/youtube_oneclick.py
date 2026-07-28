"""
Norfmare one-click YouTube kit for ComfyUI
Runs entirely in-process - no llama-server, no external services to start.

  - NorfmareTranscribe : video/audio file -> transcript (faster-whisper)
  - NorfmareYouTubeKit  : transcript -> 5 titles, description, max tags,
                          and 3 DISTINCT thumbnail prompts (local GGUF via
                          llama-cpp-python, loaded inside ComfyUI)

Wire  Transcribe -> YouTubeKit -> three Flux branches (+ your numbered savers)
and text savers. The whole thing is then a single Queue Prompt.

ONE-TIME SETUP (from your ComfyUI portable root):
  python_embeded\\python.exe -m pip install llama-cpp-python
  (faster-whisper is already in your env from the Reference Pool node)

Put a small instruct GGUF on disk, e.g.
  C:\\models\\Qwen2.5-7B-Instruct-Q4_K_M.gguf   (good quality)
  C:\\models\\Qwen2.5-3B-Instruct-Q4_K_M.gguf   (~2x faster on CPU)
and point the node's model_path at it. Use a standard quant (Q4_K_M / Q5_K_M /
Q8_0) - your MXFP4 models may not load under the pip build of llama.cpp.

MIT - Norfmare
"""

import os
import gc
import json


# ---------- lazy, friendly imports ----------

def _require_llama():
    try:
        from llama_cpp import Llama
        return Llama
    except Exception:
        raise RuntimeError(
            "[Norfmare] llama-cpp-python is not installed. From your ComfyUI "
            "portable root run:\n"
            "    python_embeded\\python.exe -m pip install llama-cpp-python\n"
            "(A CPU build is fine; you have the MSVC toolchain if it builds from source.)"
        )


def _require_whisper():
    try:
        from faster_whisper import WhisperModel
        return WhisperModel
    except Exception:
        raise RuntimeError(
            "[Norfmare] faster-whisper is not installed. Run:\n"
            "    python_embeded\\python.exe -m pip install faster-whisper"
        )


# ---------- helpers ----------

def _extract_json(text):
    """Defensive parse: strip ``` fences, grab the outermost { ... }."""
    text = (text or "").strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.lstrip().lower().startswith("json"):
                text = text.lstrip()[4:]
            text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def _cap_tags(tags_list, max_chars=480):
    """Join tags, comma-separated, staying under YouTube's ~500 char total."""
    out, total = [], 0
    for t in tags_list:
        t = str(t).strip()
        if not t:
            continue
        add = len(t) + (2 if out else 0)
        if total + add > max_chars:
            break
        out.append(t)
        total += add
    return ", ".join(out)


# ---------- model caches (load once per ComfyUI session) ----------

_LLM_CACHE = {}
_WHISPER_CACHE = {}


def _get_llm(model_path, n_ctx, n_gpu_layers, n_threads, chat_format):
    cf = (chat_format or "").strip() or None
    key = (model_path, int(n_ctx), int(n_gpu_layers), int(n_threads), cf or "")
    if key in _LLM_CACHE:
        return _LLM_CACHE[key]
    Llama = _require_llama()
    if not model_path or not os.path.isfile(model_path):
        raise RuntimeError(f"[Norfmare] GGUF not found at: {model_path}")
    llm = Llama(
        model_path=model_path,
        n_ctx=int(n_ctx),
        n_gpu_layers=int(n_gpu_layers),
        n_threads=(int(n_threads) if int(n_threads) > 0 else None),
        chat_format=cf,
        verbose=False,
    )
    _LLM_CACHE[key] = llm
    return llm


# ---------- nodes ----------

class NorfmareTranscribe:
    """video/audio file path -> transcript (faster-whisper, in-process)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "media_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "model_size": ("STRING", {"default": "large-v3"}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "compute_type": ("STRING", {"default": "float16"}),
                "language": ("STRING", {"default": ""}),
                "beam_size": ("INT", {"default": 5, "min": 1, "max": 10}),
                "free_after": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("transcript",)
    FUNCTION = "run"
    CATEGORY = "Norfmare/LLM"

    def run(self, media_path, model_size="large-v3", device="cuda",
            compute_type="float16", language="", beam_size=5, free_after=True):
        media_path = (media_path or "").strip().strip('"')
        if not media_path or not os.path.isfile(media_path):
            raise RuntimeError(f"[Norfmare] media file not found: {media_path}")
        WhisperModel = _require_whisper()

        key = (model_size, device, compute_type)
        model = _WHISPER_CACHE.get(key)
        if model is None:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            if not free_after:
                _WHISPER_CACHE[key] = model

        lang = language.strip() or None
        segments, _info = model.transcribe(media_path, beam_size=int(beam_size), language=lang)
        transcript = " ".join(s.text.strip() for s in segments).strip()

        if free_after:
            _WHISPER_CACHE.pop(key, None)
            del model
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

        if not transcript:
            raise RuntimeError("[Norfmare] transcription produced no text.")
        return (transcript,)


KIT_SYSTEM_PROMPT = """You write YouTube metadata for a creator's video, from its transcript.

Return ONE JSON object with exactly these fields:
- "titles": array of exactly 5 DISTINCT title options. Each clear and specific, under 70 characters, punchy, not clickbait, no emoji. Vary the angle across the five.
- "description": 2-4 short paragraphs. The first two lines must stand alone and say what the video is and why it's worth watching. End with 2-3 relevant #hashtags.
- "tags": array of 15-25 short, relevant search tags (single words or short phrases), most important first.
- "thumbnails": array of exactly 3 DISTINCT thumbnail image concepts. Each is one vivid sentence describing the scene/subject only - no text overlays, no camera jargon. Make the three visually different from each other.

Write in the same language as the transcript. Be honest to the content; never invent claims the video doesn't support. Output only the JSON object."""

KIT_SCHEMA = {
    "type": "object",
    "properties": {
        "titles": {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 5},
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 10, "maxItems": 25},
        "thumbnails": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
    },
    "required": ["titles", "description", "tags", "thumbnails"],
    "additionalProperties": False,
}


class NorfmareYouTubeKit:
    """transcript -> 5 titles, description, max tags, 3 thumbnail prompts (local GGUF)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "model_path": ("STRING", {"default": "C:\\models\\Qwen2.5-7B-Instruct-Q4_K_M.gguf"}),
                "channel_context": ("STRING", {"multiline": True, "default": ""}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 1200, "min": 64, "max": 8192}),
                "n_ctx": ("INT", {"default": 8192, "min": 1024, "max": 32768}),
                "n_gpu_layers": ("INT", {"default": 0, "min": 0, "max": 200}),
                "n_threads": ("INT", {"default": 0, "min": 0, "max": 64}),
                "chat_format": ("STRING", {"default": ""}),
                "max_transcript_chars": ("INT", {"default": 16000, "min": 500, "max": 200000}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("titles", "description", "tags",
                    "thumb_prompt_1", "thumb_prompt_2", "thumb_prompt_3")
    FUNCTION = "run"
    CATEGORY = "Norfmare/LLM"

    def run(self, transcript, model_path="", channel_context="", temperature=0.7,
            max_tokens=1200, n_ctx=8192, n_gpu_layers=0, n_threads=0,
            chat_format="", max_transcript_chars=16000):
        transcript = (transcript or "").strip()
        if not transcript:
            raise RuntimeError("[Norfmare] empty transcript.")
        if len(transcript) > max_transcript_chars:
            transcript = transcript[:max_transcript_chars] + "\n[...truncated...]"

        system_prompt = KIT_SYSTEM_PROMPT
        if channel_context and channel_context.strip():
            system_prompt += "\n\nChannel context (voice/brand to match):\n" + channel_context.strip()

        llm = _get_llm(model_path, n_ctx, n_gpu_layers, n_threads, chat_format)
        result = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Transcript:\n\n" + transcript},
            ],
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            response_format={"type": "json_object", "schema": KIT_SCHEMA},
        )
        raw = result["choices"][0]["message"]["content"]

        try:
            obj = _extract_json(raw)
        except Exception as e:
            raise RuntimeError(f"[Norfmare] could not parse JSON: {e}\nRaw:\n{raw[:800]}")

        titles_list = [str(t).strip() for t in obj.get("titles", []) if str(t).strip()][:5]
        while len(titles_list) < 5:
            titles_list.append("")
        titles = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles_list))

        description = str(obj.get("description", "")).strip()

        tags_val = obj.get("tags", [])
        tags = _cap_tags(tags_val if isinstance(tags_val, list) else [])

        thumbs = [str(t).strip() for t in obj.get("thumbnails", []) if str(t).strip()][:3]
        while len(thumbs) < 3:
            thumbs.append(thumbs[-1] if thumbs else "")
        t1, t2, t3 = thumbs[0], thumbs[1], thumbs[2]

        return (titles, description, tags, t1, t2, t3)


NODE_CLASS_MAPPINGS = {
    "NorfmareTranscribe": NorfmareTranscribe,
    "NorfmareYouTubeKit": NorfmareYouTubeKit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NorfmareTranscribe": "Norfmare Transcribe (whisper)",
    "NorfmareYouTubeKit": "Norfmare YouTube Kit (local LLM)",
}
