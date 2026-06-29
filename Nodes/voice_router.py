"""
voice_router.py  -- module of the norfmare_nodes pack (lives in the Nodes folder).

The voice counterpart of CharacterRouterNorfmare. Where the character router picks
which DRAWING to show, this picks which VOICE to clone -- by the same filename-tag
logic, read straight out of the spoken text.

It is a drop-in replacement for the selection half of TTSReferencePoolNorfmare:
it outputs the same (ref_audio, ref_text, report) lists, so it wires into your
Qwen3-TTS voice-clone node exactly where the reference pool did. The only
difference is WHICH clip each chunk gets: instead of rotating through the pool,
the speaker named in the chunk decides.

Folder + tag, same as the character router:
    voices folder ->  voice_<tag>.<wav/flac/mp3/ogg/m4a>
    voice_dork_boy.wav  -> tag "dork_boy"
    voice_wizard.wav    -> tag "wizard"
Use the SAME tags as your characters so one script drives both routers.

How a chunk picks its voice:
    1. If the chunk starts with a speaker label ("dork_boy: ...") that wins.
    2. Otherwise the first voice tag mentioned anywhere in the chunk wins.
    3. If a chunk names no one, fall back per `no_match`:
         previous - keep the last speaker's voice (carries multi-chunk monologues)
         first    - use the first voice in the folder
         error    - stop, so you can fix the script
Sidecar transcripts (.txt next to each clip) are auto-created with faster-whisper
the first time, exactly like the reference pool, and reused after.

Wiring:
    TTS Chunker `chunk` (the list)  ->  Voice Router `chunks`
    Voice Router `ref_audio` / `ref_text`  ->  your Qwen3-TTS voice-clone node
(Feed the same chunker `chunk` list into the TTS text input as before.)
"""

import os
import re
import glob
import torch
from .helpers import *  # _load_audio_file, _clean_path, etc. (same source audio_nodes.py uses)

_VOICE_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def _vr_collect_tags(folder, prefix):
    """{tag: filepath} for voice clips that carry the prefix; tag = name minus prefix."""
    tags, skipped = {}, []
    prefix_low = (prefix or "").lower()
    if not folder or not os.path.isdir(folder):
        return tags, skipped, False
    files = []
    for ext in _VOICE_EXTS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    for path in sorted(set(files)):
        stem = os.path.splitext(os.path.basename(path))[0]
        low = stem.lower()
        if prefix_low:
            if not low.startswith(prefix_low):
                skipped.append(os.path.basename(path))
                continue
            tag = stem[len(prefix):]
        else:
            tag = stem
        tag = tag.strip().lower()
        if tag:
            tags[tag] = path
    return tags, skipped, True


def _vr_leading_speaker(text_low, tags):
    """If the chunk opens with 'tag:' return that tag."""
    m = re.match(r"\s*([\w ]+?)\s*:", text_low)
    if not m:
        return None
    label = m.group(1).strip()
    for variant in (label, label.replace(" ", "_")):
        if variant in tags:
            return variant
    return None


def _vr_first_mention(text_low, tags):
    """Earliest whole-word tag mentioned anywhere; '_' also matches ' '."""
    best_tag, best_pos = None, None
    for tag in tags:
        for variant in {tag, tag.replace("_", " ")}:
            if not variant:
                continue
            m = re.search(r"(?<!\w)" + re.escape(variant) + r"(?!\w)", text_low)
            if m and (best_pos is None or m.start() < best_pos):
                best_pos, best_tag = m.start(), tag
    return best_tag


class VoiceRouterNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chunks": ("STRING", {"forceInput": True, "tooltip": "Wire the TTS Chunker's 'chunk' list output here."}),
                "voices_path": ("STRING", {"default": "input/voice_refs/", "tooltip": "Folder of voice_<tag>.wav clips."}),
            },
            "optional": {
                "voice_prefix": ("STRING", {"default": "voice_"}),
                "no_match": (["previous", "first", "error"], {"default": "previous"}),
                "max_seconds": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 60.0, "step": 0.5}),
                "whisper_model": (["tiny", "base", "small", "medium", "large-v3"], {"default": "medium"}),
                "whisper_language": (["auto", "en", "no", "nb", "nn"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("ref_audio", "ref_text", "report")
    OUTPUT_IS_LIST = (True, True, False)
    INPUT_IS_LIST = True
    FUNCTION = "route"
    CATEGORY = "Norfmare/tts"

    def _load(self, path, max_seconds):
        wav, sr = _load_audio_file(path)
        max_samples = int(max_seconds * sr)
        if wav.shape[-1] > max_samples:
            wav = wav[..., :max_samples]
        return {"waveform": wav.unsqueeze(0), "sample_rate": int(sr)}

    def _load_text(self, path):
        txt_path = os.path.splitext(path)[0] + ".txt"
        if os.path.isfile(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception:
                pass
        return ""

    def _ensure_transcripts(self, paths, whisper_model_size, language):
        missing = [p for p in paths if not os.path.isfile(os.path.splitext(p)[0] + ".txt")]
        if not missing:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeError("Auto-transcription requires faster-whisper.\n"
                               "Install with: pip install faster-whisper\n"
                               "Or hand-create sidecar .txt files alongside each voice clip.")
        print(f"[Voice Router] Transcribing {len(missing)} new voice clip(s) with faster-whisper '{whisper_model_size}'...")
        try:
            model = WhisperModel(whisper_model_size, device="cuda", compute_type="float16")
        except Exception:
            print("  (CUDA backend unavailable, falling back to CPU)")
            model = WhisperModel(whisper_model_size, device="cpu", compute_type="int8")
        lang_arg = None if language == "auto" else language
        for p in missing:
            print(f"  -> {os.path.basename(p)}")
            segments, info = model.transcribe(p, language=lang_arg)
            text = " ".join(s.text.strip() for s in segments).strip()
            with open(os.path.splitext(p)[0] + ".txt", "w", encoding="utf-8") as f:
                f.write(text)
        del model
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def route(self, chunks, voices_path, voice_prefix=("voice_",), no_match=("previous",),
              max_seconds=(15.0,), whisper_model=("medium",), whisper_language=("auto",)):
        # INPUT_IS_LIST -> every arg arrives as a list; chunks is the real list, the rest are 1-element
        def first(x, default):
            return x[0] if isinstance(x, list) and x else (x if not isinstance(x, list) else default)
        folder = _clean_path(first(voices_path, ""))
        prefix = first(voice_prefix, "voice_")
        fb = first(no_match, "previous")
        max_s = float(first(max_seconds, 15.0))
        wm = first(whisper_model, "medium")
        wl = first(whisper_language, "auto")
        chunk_list = list(chunks) if isinstance(chunks, list) else [chunks]

        tags, skipped, folder_ok = _vr_collect_tags(folder, prefix)
        for f in skipped:
            print(f"[Voice Router] WARNING '{f}' lacks prefix '{prefix}'; skipped")
        if not folder_ok:
            raise ValueError(f"Voice folder not found: {folder}")
        if not tags:
            raise ValueError(f"No voice clips matching '{prefix}*' in {folder} "
                             f"(looked for {', '.join(_VOICE_EXTS)}).")

        self._ensure_transcripts(list(tags.values()), wm, wl)
        sorted_tags = sorted(tags.keys())

        out_audio, out_text, picks = [], [], []
        last = None
        cache_a, cache_t = {}, {}
        for i, ch in enumerate(chunk_list, 1):
            low = (ch or "").lower()
            tag = _vr_leading_speaker(low, tags) or _vr_first_mention(low, tags)
            if tag is None:
                if fb == "previous" and last is not None:
                    tag = last
                elif fb == "error":
                    raise ValueError(f"Chunk {i} names no known voice and no_match=error.\n  chunk: {ch[:80]}")
                else:  # first (or previous with nothing yet)
                    tag = last if (fb == "previous" and last) else sorted_tags[0]
                    print(f"[Voice Router] chunk {i}: no speaker tag -> fallback '{tag}'")
            last = tag
            path = tags[tag]
            if path not in cache_a:
                cache_a[path] = self._load(path, max_s)
                cache_t[path] = self._load_text(path)
            out_audio.append(cache_a[path])
            out_text.append(cache_t[path])
            picks.append(tag)

        seq = " -> ".join(picks[:8]) + (" ..." if len(picks) > 8 else "")
        print(f"[Voice Router] {len(chunk_list)} chunks | pool {len(tags)} voices {sorted_tags} | sequence: {seq}")
        missing_txt = sorted({t for t in set(picks) if not cache_t.get(tags[t])})
        report = f"Voices: {len(tags)} in '{folder}' | chunks: {len(chunk_list)} | sequence: {seq}"
        if missing_txt:
            report += f"\nNo transcript .txt yet for: {', '.join(missing_txt)}"
        return (out_audio, out_text, report)


NODE_CLASS_MAPPINGS = {"VoiceRouterNorfmare": VoiceRouterNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"VoiceRouterNorfmare": "Voice Router (Norfmare)"}
