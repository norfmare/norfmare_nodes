# audio_tts_insert_norfmare.py
# Norfmare — TTS insert / replace ("audio inpainting") for existing recordings.
#
# Three nodes:
#   1. AudioEditLocatorNorfmare   — mark WHAT to replace (or WHERE to insert),
#                                   by spoken text (faster-whisper word timestamps)
#                                   or by manual times.
#   2. VoiceRefFromContextNorfmare — extract the closest clean speech next to the
#                                   edit point as the Qwen3-TTS clone reference,
#                                   auto-transcribed (language forced, default "no",
#                                   because Whisper once mislabeled Norwegian as
#                                   Swedish and caused a model overrun).
#   3. AudioTTSSpliceNorfmare      — splice the generated TTS back into the source:
#                                   resample, channel-match, loudness-match to the
#                                   surrounding speech, zero-cross snap, equal-power
#                                   crossfades.
#
# Wiring:
#   LoadAudio -> AudioEditLocatorNorfmare -> VoiceRefFromContextNorfmare
#     -> (ref audio + ref text) -> your Qwen3-TTS clone node (+ new text)
#     -> [TTSAudioCleanupNorfmare optional] -> AudioTTSSpliceNorfmare -> SaveAudioNorfmare
#
# Drop this file into norfmare_nodes/ — the auto-discovery __init__ picks up
# NODE_CLASS_MAPPINGS. Only hard dependency is torch; faster-whisper is imported
# lazily and only needed for text-locate / ref transcription (already installed
# for TTSReferencePoolNorfmare). torchaudio is used for resampling if available,
# with a pure-torch fallback (no torchaudio I/O is touched — that's what broke
# on the Windows portable install, not the DSP functions).

import difflib
import hashlib
import math
import re

import torch

CATEGORY = "Norfmare/Audio"

# --------------------------------------------------------------------------- #
#  Basic audio helpers (ComfyUI AUDIO = {"waveform": [B, C, T], "sample_rate"}) #
# --------------------------------------------------------------------------- #


def _unpack(audio):
    """AUDIO dict -> (wave [C, T] float32 cpu, sample_rate)."""
    w = audio["waveform"]
    if w.dim() == 3:
        w = w[0]
    elif w.dim() == 1:
        w = w.unsqueeze(0)
    return w.float().cpu().contiguous(), int(audio["sample_rate"])


def _pack(wave_ct, sr):
    return {"waveform": wave_ct.unsqueeze(0).contiguous(), "sample_rate": int(sr)}


def _mono(wave_ct):
    return wave_ct.mean(dim=0)


def _resample(wave_ct, sr_from, sr_to):
    if sr_from == sr_to:
        return wave_ct
    try:
        import torchaudio  # DSP only — no file I/O

        return torchaudio.functional.resample(wave_ct, sr_from, sr_to)
    except Exception:
        n_new = max(1, int(round(wave_ct.shape[-1] * sr_to / sr_from)))
        y = torch.nn.functional.interpolate(
            wave_ct.unsqueeze(0), size=n_new, mode="linear", align_corners=False
        )
        return y[0]


def _match_channels(wave_ct, channels):
    c = wave_ct.shape[0]
    if c == channels:
        return wave_ct
    if c == 1:
        return wave_ct.repeat(channels, 1)
    if channels == 1:
        return wave_ct.mean(dim=0, keepdim=True)
    return wave_ct[:channels]


# --------------------------------------------------------------------------- #
#  Energy VAD / loudness helpers                                               #
# --------------------------------------------------------------------------- #


def _frame_rms(mono, sr, frame_ms=30):
    hop = max(1, int(sr * frame_ms / 1000))
    n_frames = max(1, mono.shape[0] // hop)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = torch.sqrt((trimmed**2).mean(dim=1) + 1e-12)
    return rms, hop


def _speech_mask(mono, sr, frame_ms=30, floor_db=-45.0, rel_db=20.0):
    """Boolean mask per frame: True where there's speech-level energy."""
    rms, hop = _frame_rms(mono, sr, frame_ms)
    db = 20.0 * torch.log10(rms + 1e-9)
    thr = max(floor_db, float(db.max()) - rel_db)
    return db > thr, hop


def _speech_rms(mono, sr):
    """RMS over speech-active frames only (falls back to full-signal RMS)."""
    mask, _ = _speech_mask(mono, sr)
    rms, _ = _frame_rms(mono, sr)
    if mask.any():
        return float(torch.sqrt((rms[mask] ** 2).mean()))
    return float(torch.sqrt((mono**2).mean() + 1e-12))


def _trim_edge_silence(wave_ct, sr, pad_ms=40):
    """Cut leading/trailing silence, keep a small pad."""
    mono = _mono(wave_ct)
    mask, hop = _speech_mask(mono, sr)
    idx = torch.nonzero(mask).flatten()
    if idx.numel() == 0:
        return wave_ct
    pad = int(sr * pad_ms / 1000)
    a = max(0, int(idx.min()) * hop - pad)
    b = min(wave_ct.shape[-1], (int(idx.max()) + 1) * hop + pad)
    return wave_ct[:, a:b]


def _snap_zero_cross(mono, idx, sr, max_ms=5.0):
    """Move a sample index to the nearest zero crossing within ±max_ms."""
    r = max(1, int(sr * max_ms / 1000))
    lo = max(1, idx - r)
    hi = min(mono.shape[0] - 1, idx + r)
    if hi <= lo + 1:
        return idx
    seg = mono[lo:hi]
    sign = torch.sign(seg)
    zc = torch.nonzero(sign[:-1] * sign[1:] <= 0).flatten()
    if zc.numel() == 0:
        return idx
    best = zc[torch.argmin(torch.abs(zc + lo - idx))]
    return int(best) + lo


def _xfade_join(a, b, n):
    """Equal-power crossfade join of [C, Ta] and [C, Tb] (overlap = n samples)."""
    if n <= 0 or a.shape[-1] == 0 or b.shape[-1] == 0:
        return torch.cat([a, b], dim=-1)
    n = min(n, a.shape[-1], b.shape[-1])
    t = torch.linspace(0.0, math.pi / 2.0, n)
    fade_out = torch.cos(t).unsqueeze(0)
    fade_in = torch.sin(t).unsqueeze(0)
    overlap = a[:, -n:] * fade_out + b[:, :n] * fade_in
    return torch.cat([a[:, :-n], overlap, b[:, n:]], dim=-1)


# --------------------------------------------------------------------------- #
#  faster-whisper (lazy, cached)                                               #
# --------------------------------------------------------------------------- #

_WHISPER_MODELS = {}
_TRANSCRIPT_CACHE = {}


def _load_whisper(model_size):
    if model_size in _WHISPER_MODELS:
        return _WHISPER_MODELS[model_size]
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError(
            "faster-whisper is not installed in this ComfyUI environment. "
            "TTSReferencePoolNorfmare uses it too, so: pip install faster-whisper"
        )
    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
    _WHISPER_MODELS[model_size] = model
    return model


def _fingerprint(mono16k, model_size, language):
    step = max(1, mono16k.shape[0] // 4096)
    small = (mono16k[::step].clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
    return (hashlib.sha1(small).hexdigest(), int(mono16k.shape[0]), model_size, language)


def _transcribe_words(mono, sr, model_size, language):
    """-> (words: [{word, start, end}], full_text, detected_language)."""
    import numpy as np

    m16 = _resample(mono.unsqueeze(0), sr, 16000)[0].contiguous()
    key = _fingerprint(m16, model_size, language or "")
    if key in _TRANSCRIPT_CACHE:
        return _TRANSCRIPT_CACHE[key]

    model = _load_whisper(model_size)
    lang = language.strip() or None
    segments, info = model.transcribe(
        m16.numpy().astype(np.float32),
        language=lang,
        word_timestamps=True,
        beam_size=5,
    )
    words, texts = [], []
    for seg in segments:
        texts.append(seg.text)
        for w in seg.words or []:
            words.append({"word": w.word, "start": float(w.start), "end": float(w.end)})
    result = (words, "".join(texts).strip(), getattr(info, "language", lang or "?"))
    _TRANSCRIPT_CACHE[key] = result
    return result


_NORM_RE = re.compile(r"[^\w]+", flags=re.UNICODE)


def _norm_token(t):
    return _NORM_RE.sub("", t.lower())


def _find_phrase(words, phrase):
    """Fuzzy-match a spoken phrase against word timestamps.
    -> (first_word_index, last_word_index, score)."""
    query = [q for q in (_norm_token(t) for t in phrase.split()) if q]
    if not query:
        raise ValueError("find_text is empty — give me the words to locate.")
    tokens = [_norm_token(w["word"]) for w in words]
    if len(tokens) < len(query):
        raise ValueError("The phrase is longer than the whole transcript.")
    best_score, best_i = -1.0, None
    L = len(query)
    for i in range(len(tokens) - L + 1):
        window = tokens[i : i + L]
        score = sum(
            difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(query, window)
        ) / L
        if score > best_score:
            best_score, best_i = score, i
    if best_i is None or best_score < 0.55:
        preview = " ".join(w["word"].strip() for w in words)[:600]
        raise ValueError(
            f"Couldn't find «{phrase}» in the audio (best match {best_score:.2f}). "
            f"Transcript starts: {preview}"
        )
    return best_i, best_i + L - 1, best_score


def _context_report(words, edit_start, edit_end, window_s=4.0):
    before, cut, after = [], [], []
    for w in words:
        mid = (w["start"] + w["end"]) / 2.0
        token = w["word"].strip()
        if edit_start <= mid <= edit_end and edit_end > edit_start:
            cut.append(token)
        elif edit_start - window_s <= mid < edit_start:
            before.append(token)
        elif edit_end < mid <= edit_end + window_s:
            after.append(token)
    if edit_end > edit_start:
        return f"… {' '.join(before)} [CUT: {' '.join(cut)}] {' '.join(after)} …"
    return f"… {' '.join(before)} [INSERT HERE] {' '.join(after)} …"


# --------------------------------------------------------------------------- #
#  Node 1 — locate the edit                                                    #
# --------------------------------------------------------------------------- #


class AudioEditLocatorNorfmare:
    """Marks the edit region. 'replace' cuts a span, 'insert' is a point
    (edit_start == edit_end). Locate by spoken text or by manual times."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "mode": (["replace", "insert"],),
                "locate_by": (["text", "time"],),
                "find_text": ("STRING", {"default": "", "multiline": True,
                                          "tooltip": "replace: the words to remove. insert: the anchor phrase."}),
                "insert_side": (["after_match", "before_match"],),
                "start_time": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "end_time": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "language": ("STRING", {"default": "no",
                                         "tooltip": "Forced Whisper language. Empty = auto-detect (risky: no→sv bug)."}),
                "whisper_model": (["medium", "large-v3", "large-v2", "small", "base"],),
            }
        }

    RETURN_TYPES = ("AUDIO", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("audio", "edit_start", "edit_end", "report")
    FUNCTION = "locate"
    CATEGORY = CATEGORY

    def locate(self, audio, mode, locate_by, find_text, insert_side,
               start_time, end_time, language, whisper_model):
        wave, sr = _unpack(audio)
        duration = wave.shape[-1] / sr

        if locate_by == "time":
            s = max(0.0, min(float(start_time), duration))
            e = s if mode == "insert" else max(0.0, min(float(end_time), duration))
            if mode == "replace" and e < s:
                s, e = e, s
            report = (f"mode={mode} by time | edit {s:.3f}s → {e:.3f}s "
                      f"(cut {e - s:.3f}s) | source {duration:.2f}s")
            print(f"[Audio Edit Locator] {report}")
            return (audio, s, e, report)

        # locate by text
        mono = _mono(wave)
        words, full_text, det_lang = _transcribe_words(mono, sr, whisper_model, language)
        if not words:
            raise ValueError("Whisper found no words in this audio.")
        i, j, score = _find_phrase(words, find_text)

        if mode == "replace":
            # cut in the gaps between neighbours when they exist
            if i > 0 and words[i - 1]["end"] < words[i]["start"]:
                s = (words[i - 1]["end"] + words[i]["start"]) / 2.0
            else:
                s = max(0.0, words[i]["start"] - 0.02)
            if j < len(words) - 1 and words[j]["end"] < words[j + 1]["start"]:
                e = (words[j]["end"] + words[j + 1]["start"]) / 2.0
            else:
                e = min(duration, words[j]["end"] + 0.02)
        else:  # insert
            if insert_side == "after_match":
                if j < len(words) - 1 and words[j]["end"] < words[j + 1]["start"]:
                    s = (words[j]["end"] + words[j + 1]["start"]) / 2.0
                else:
                    s = min(duration, words[j]["end"] + 0.02)
            else:
                if i > 0 and words[i - 1]["end"] < words[i]["start"]:
                    s = (words[i - 1]["end"] + words[i]["start"]) / 2.0
                else:
                    s = max(0.0, words[i]["start"] - 0.02)
            e = s

        ctx = _context_report(words, s, e)
        report = (f"mode={mode} by text | match score {score:.2f} | lang={det_lang} | "
                  f"edit {s:.3f}s → {e:.3f}s (cut {e - s:.3f}s)\n{ctx}")
        print(f"[Audio Edit Locator] {report}")
        return (audio, float(s), float(e), report)


# --------------------------------------------------------------------------- #
#  Node 2 — clone reference from the nearest context                           #
# --------------------------------------------------------------------------- #


class VoiceRefFromContextNorfmare:
    """Extracts the closest clean speech next to the edit point as the
    Qwen3-TTS voice-clone reference, and transcribes it (forced language)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "edit_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "edit_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "ref_seconds": ("FLOAT", {"default": 9.0, "min": 2.0, "max": 30.0, "step": 0.5}),
                "side": (["auto", "before", "after"],),
                "guard_ms": ("INT", {"default": 60, "min": 0, "max": 1000,
                                      "tooltip": "Keep this far away from the cut so the removed word doesn't bleed into the reference."}),
                "transcribe_ref": ("BOOLEAN", {"default": True}),
                "language": ("STRING", {"default": "no"}),
                "whisper_model": (["medium", "large-v3", "large-v2", "small", "base"],),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("ref_audio", "ref_text", "report")
    FUNCTION = "extract"
    CATEGORY = CATEGORY

    def _grab(self, wave, mono, sr, edit_start, edit_end, side, ref_seconds, guard_s):
        """Returns (segment [C,T], seg_start_time, speech_seconds) or None."""
        duration = mono.shape[0] / sr
        span = ref_seconds * 2.0
        if side == "before":
            hi = max(0.0, edit_start - guard_s)
            lo = max(0.0, hi - span)
            anchor = "end"
        else:
            lo = min(duration, edit_end + guard_s)
            hi = min(duration, lo + span)
            anchor = "start"
        a, b = int(lo * sr), int(hi * sr)
        if b - a < int(0.5 * sr):
            return None
        seg_mono = mono[a:b]
        mask, hop = _speech_mask(seg_mono, sr)
        if not mask.any():
            return None
        speech_s = float(mask.sum()) * hop / sr

        # trim outer silence
        first = int(torch.nonzero(mask).min()) * hop
        last = (int(torch.nonzero(mask).max()) + 1) * hop
        a2, b2 = a + first, a + last

        # keep the ref_seconds closest to the edit
        n = int(ref_seconds * sr)
        if b2 - a2 > n:
            if anchor == "end":
                a2 = b2 - n
            else:
                b2 = a2 + n
            # drop a partial word on the far edge if there's silence within 1 s
            m2, hop2 = _speech_mask(mono[a2:b2], sr)
            sil = torch.nonzero(~m2).flatten()
            if sil.numel():
                if anchor == "end":
                    f = int(sil.min())
                    if 0 < f * hop2 < sr:
                        a2 += f * hop2
                else:
                    f = int(sil.max())
                    if 0 < (m2.shape[0] - 1 - f) * hop2 < sr:
                        b2 = a2 + f * hop2
        return wave[:, a2:b2], a2 / sr, speech_s

    def extract(self, audio, edit_start, edit_end, ref_seconds, side, guard_ms,
                transcribe_ref, language, whisper_model):
        wave, sr = _unpack(audio)
        mono = _mono(wave)
        guard_s = guard_ms / 1000.0
        edit_start, edit_end = float(edit_start), float(edit_end)
        if edit_end < edit_start:
            edit_start, edit_end = edit_end, edit_start

        candidates = []
        if side in ("auto", "before"):
            g = self._grab(wave, mono, sr, edit_start, edit_end, "before", ref_seconds, guard_s)
            if g:
                candidates.append(("before",) + g)
        if side in ("auto", "after"):
            g = self._grab(wave, mono, sr, edit_start, edit_end, "after", ref_seconds, guard_s)
            if g:
                candidates.append(("after",) + g)
        if not candidates:
            raise ValueError("No speech found next to the edit point — can't build a clone reference.")

        if side == "auto" and len(candidates) == 2:
            b, a = candidates[0], candidates[1]
            # prefer 'before' unless 'after' clearly has more speech
            chosen = a if a[3] > b[3] * 1.2 else b
        else:
            chosen = candidates[0]

        chosen_side, seg, seg_t0, speech_s = chosen
        seg = _trim_edge_silence(seg, sr)
        ref_dur = seg.shape[-1] / sr

        ref_text = ""
        det_lang = language or "?"
        if transcribe_ref:
            _, ref_text, det_lang = _transcribe_words(_mono(seg), sr, whisper_model, language)

        warn = " | WARNING: ref under 3 s — clone quality will suffer" if ref_dur < 3.0 else ""
        report = (f"ref side={chosen_side} | {seg_t0:.2f}s → {seg_t0 + ref_dur:.2f}s "
                  f"({ref_dur:.2f}s, speech≈{speech_s:.1f}s) | lang={det_lang}{warn}\n"
                  f"ref_text: {ref_text}")
        print(f"[Voice Ref] {report}")
        return (_pack(seg, sr), ref_text, report)


# --------------------------------------------------------------------------- #
#  Node 3 — splice the TTS back in                                             #
# --------------------------------------------------------------------------- #


class AudioTTSSpliceNorfmare:
    """Cuts [edit_start, edit_end] out of the source and splices the generated
    TTS in: resampled, channel-matched, loudness-matched to the neighbouring
    speech, zero-cross snapped, equal-power crossfaded."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "tts_audio": ("AUDIO",),
                "edit_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "edit_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "crossfade_ms": ("INT", {"default": 60, "min": 0, "max": 500}),
                "match_loudness": ("BOOLEAN", {"default": True}),
                "trim_tts_silence": ("BOOLEAN", {"default": True}),
                "lead_gap_ms": ("INT", {"default": 0, "min": 0, "max": 2000,
                                         "tooltip": "Silence before the inserted speech, for pacing."}),
                "tail_gap_ms": ("INT", {"default": 0, "min": 0, "max": 2000}),
                "snap_zero_cross": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "splice"
    CATEGORY = CATEGORY

    def splice(self, audio, tts_audio, edit_start, edit_end, crossfade_ms,
               match_loudness, trim_tts_silence, lead_gap_ms, tail_gap_ms,
               snap_zero_cross):
        src, sr = _unpack(audio)
        tts, tts_sr = _unpack(tts_audio)
        channels = src.shape[0]
        duration = src.shape[-1] / sr

        tts = _resample(tts, tts_sr, sr)
        tts = _match_channels(tts, channels)
        if trim_tts_silence:
            tts = _trim_edge_silence(tts, sr)

        edit_start, edit_end = float(edit_start), float(edit_end)
        if edit_end < edit_start:
            edit_start, edit_end = edit_end, edit_start
        s0 = max(0, min(int(edit_start * sr), src.shape[-1]))
        s1 = max(s0, min(int(edit_end * sr), src.shape[-1]))

        mono_src = _mono(src)
        if snap_zero_cross:
            s0 = _snap_zero_cross(mono_src, s0, sr)
            s1 = max(s0, _snap_zero_cross(mono_src, s1, sr))

        gain_db = 0.0
        if match_loudness and tts.shape[-1] > 0:
            ctx = torch.cat([
                mono_src[max(0, s0 - 3 * sr): s0],
                mono_src[s1: min(mono_src.shape[0], s1 + 3 * sr)],
            ])
            if ctx.numel() > sr // 10:
                target = _speech_rms(ctx, sr)
                current = _speech_rms(_mono(tts), sr)
                if current > 1e-6:
                    gain = max(10 ** (-12 / 20), min(10 ** (12 / 20), target / current))
                    tts = tts * gain
                    gain_db = 20.0 * math.log10(gain)

        def silence(ms):
            return torch.zeros(channels, int(sr * ms / 1000))

        insert = torch.cat([silence(lead_gap_ms), tts, silence(tail_gap_ms)], dim=-1)

        n = int(sr * crossfade_ms / 1000)
        a, b = src[:, :s0], src[:, s1:]
        out = _xfade_join(_xfade_join(a, insert, n), b, n)
        peak = float(out.abs().max()) if out.numel() else 0.0
        if peak > 0.999:
            out = out * (0.999 / peak)

        report = (f"cut {s1 / sr - s0 / sr:.3f}s at {s0 / sr:.3f}s | inserted "
                  f"{insert.shape[-1] / sr:.3f}s | gain {gain_db:+.1f} dB | "
                  f"xfade {crossfade_ms} ms | {duration:.2f}s → {out.shape[-1] / sr:.2f}s")
        print(f"[TTS Splice] {report}")
        return (_pack(out, sr), report)


# --------------------------------------------------------------------------- #

NODE_CLASS_MAPPINGS = {
    "AudioEditLocatorNorfmare": AudioEditLocatorNorfmare,
    "VoiceRefFromContextNorfmare": VoiceRefFromContextNorfmare,
    "AudioTTSSpliceNorfmare": AudioTTSSpliceNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AudioEditLocatorNorfmare": "Audio Edit Locator (Norfmare)",
    "VoiceRefFromContextNorfmare": "Voice Ref From Context (Norfmare)",
    "AudioTTSSpliceNorfmare": "Audio TTS Splice (Norfmare)",
}
