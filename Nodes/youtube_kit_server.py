"""
Norfmare YouTube Kit (server) for ComfyUI
Sends a transcript to your RUNNING llama.cpp server (the MTP build with your
35B loaded) and returns 5 titles, a description, max tags, and 3 distinct
thumbnail prompts - grammar-constrained to a fixed JSON schema.

Use this when you want your smart 35B doing the writing. You only need the
server up (your existing C:\\ai-stack launcher .bat). Nothing is loaded into
ComfyUI's VRAM here - the model stays in the server process.

Pair with NorfmareTranscribe (from youtube_oneclick.py) for the transcript:
   Transcribe -> YouTube Kit (server) -> three Flux branches + text savers.

Extras:
- thumbnail_style_suffix: appended verbatim to each thumbnail prompt, so your
  Klein + LoRA renders stay on-brand (e.g. your marstylehqc trigger).
- save_to_file: writes titles/description/tags to a .txt in ComfyUI's output
  folder, so a single Queue Prompt leaves everything on disk.

No new dependency: this only uses requests (already in ComfyUI).

MIT - Norfmare
"""

import os
import json
import datetime
import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8080"


def _chat(base_url, model, system_prompt, user_prompt, max_tokens, temperature,
          response_format=None, timeout=600):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    payload = {
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if model and model.strip():
        payload["model"] = model.strip()
    if response_format is not None:
        payload["response_format"] = response_format

    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"[Norfmare] Could not reach llama-server at {url}. "
            "Launch your MTP server .bat first, and make sure base_url matches its --port."
        )
    except requests.exceptions.Timeout:
        raise RuntimeError(
            f"[Norfmare] llama-server timed out after {timeout}s. "
            "Long transcript, or raise the server's -c context size."
        )
    except requests.exceptions.HTTPError:
        raise RuntimeError(f"[Norfmare] llama-server error {r.status_code}: {r.text[:500]}")

    return r.json()["choices"][0]["message"]["content"]


def _extract_json(text):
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


def _save_metadata(titles, description, tags, prefix):
    """Write the text metadata to ComfyUI's output folder. Never raises."""
    try:
        try:
            import folder_paths
            out_dir = folder_paths.get_output_directory()
        except Exception:
            out_dir = os.path.join(os.getcwd(), "output")
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(out_dir, f"{prefix}_{stamp}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("TITLES\n" + titles + "\n\n")
            f.write("DESCRIPTION\n" + description + "\n\n")
            f.write("TAGS\n" + tags + "\n")
        print(f"[Norfmare] metadata written to {path}")
        return path
    except Exception as e:
        print(f"[Norfmare] could not write metadata file: {e}")
        return None


KIT_SYSTEM_PROMPT = """You write YouTube metadata for a creator's video, from its transcript.

Return ONE JSON object with exactly these fields:
- "titles": array of exactly 5 DISTINCT title options. Each clear and specific, under 70 characters, punchy, not clickbait, no emoji. Vary the angle across the five.
- "description": 2-4 short paragraphs. The first two lines must stand alone and say what the video is and why it's worth watching. End with 2-3 relevant #hashtags.
- "tags": array of 15-25 short, relevant search tags (single words or short phrases), most important first.
- "thumbnails": array of exactly 3 DISTINCT thumbnail image concepts. Each is one vivid sentence describing the scene/subject only - no text overlays, no camera jargon. Make the three visually different from each other.

Write in the same language as the transcript. Be honest to the content; never invent claims the video doesn't support. Output only the JSON object."""

KIT_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "youtube_kit",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "titles": {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 5},
                "description": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 10, "maxItems": 25},
                "thumbnails": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
            },
            "required": ["titles", "description", "tags", "thumbnails"],
            "additionalProperties": False,
        },
    },
}


class NorfmareYouTubeKitServer:
    """transcript -> 5 titles, description, max tags, 3 thumb prompts (via your 35B server)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
                "model": ("STRING", {"default": ""}),
                "channel_context": ("STRING", {"multiline": True, "default": ""}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 1200, "min": 64, "max": 8192}),
                "use_schema": ("BOOLEAN", {"default": True}),
                "max_transcript_chars": ("INT", {"default": 24000, "min": 500, "max": 200000}),
                "timeout": ("INT", {"default": 600, "min": 5, "max": 3600}),
                "thumbnail_style_suffix": ("STRING", {"multiline": True, "default": ""}),
                "save_to_file": ("BOOLEAN", {"default": True}),
                "filename_prefix": ("STRING", {"default": "youtube_meta"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("titles", "description", "tags",
                    "thumb_prompt_1", "thumb_prompt_2", "thumb_prompt_3")
    FUNCTION = "run"
    CATEGORY = "Norfmare/LLM"

    def run(self, transcript, base_url=DEFAULT_BASE_URL, model="", channel_context="",
            temperature=0.7, max_tokens=1200, use_schema=True,
            max_transcript_chars=24000, timeout=600,
            thumbnail_style_suffix="", save_to_file=True, filename_prefix="youtube_meta"):
        transcript = (transcript or "").strip()
        if not transcript:
            raise RuntimeError("[Norfmare] empty transcript.")
        if len(transcript) > max_transcript_chars:
            transcript = transcript[:max_transcript_chars] + "\n[...truncated...]"

        system_prompt = KIT_SYSTEM_PROMPT
        if channel_context and channel_context.strip():
            system_prompt += "\n\nChannel context (voice/brand to match):\n" + channel_context.strip()
        user_prompt = "Transcript:\n\n" + transcript

        rf = KIT_SCHEMA if use_schema else {"type": "json_object"}
        try:
            raw = _chat(base_url, model, system_prompt, user_prompt,
                        max_tokens, temperature, rf, timeout)
        except RuntimeError:
            if use_schema:
                # Older server builds may reject json_schema; retry with json_object.
                raw = _chat(base_url, model, system_prompt, user_prompt,
                            max_tokens, temperature, {"type": "json_object"}, timeout)
            else:
                raise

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

        suffix = (thumbnail_style_suffix or "").strip()
        if suffix:
            thumbs = [(t + ", " + suffix) if t else suffix for t in thumbs]

        if save_to_file:
            _save_metadata(titles, description, tags, (filename_prefix or "youtube_meta").strip())

        return (titles, description, tags, thumbs[0], thumbs[1], thumbs[2])


NODE_CLASS_MAPPINGS = {
    "NorfmareYouTubeKitServer": NorfmareYouTubeKitServer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NorfmareYouTubeKitServer": "Norfmare YouTube Kit (server / 35B)",
}
