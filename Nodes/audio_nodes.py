from .helpers import *

class FolderAudioLoader:
    _counters = {}
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": "", "multiline": False, "placeholder": "C:/path/to/audio/folder"}),
                "mode": (["auto_increment", "manual", "random"], {"default": "auto_increment"}),
                "index": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1, "tooltip": "Used when mode=manual. Also sets the starting point for auto_increment after a reset."}),
                "reset_counter": ("BOOLEAN", {"default": False, "tooltip": "Flip OFF -> ON to reset auto_increment to the index value on the next run. Fires once per transition."}),
            }
        }
    RETURN_TYPES = ("AUDIO", "STRING", "INT", "INT")
    RETURN_NAMES = ("audio", "filename", "current_index", "total_files")
    FUNCTION = "load_audio"
    CATEGORY = "Norfmare/audio"
    @classmethod
    def IS_CHANGED(cls, folder_path, mode, index, reset_counter):
        if mode in ("auto_increment", "random"): return float("NaN")
        try:
            files = _list_files(folder_path, AUDIO_EXTENSIONS)
            if 0 <= index < len(files):
                path = os.path.join(folder_path, files[index])
                return f"{path}:{os.path.getmtime(path)}"
        except Exception: pass
        return f"{folder_path}:{index}"
    def load_audio(self, folder_path, mode, index, reset_counter):
        folder_path = _clean_path(folder_path)
        if not folder_path: raise ValueError("folder_path is empty")
        if not os.path.isdir(folder_path): raise ValueError(f"Folder not found: {folder_path}")
        files = _list_files(folder_path, AUDIO_EXTENSIONS)
        if not files: raise ValueError(f"No audio files found in: {folder_path}\nSupported: {', '.join(AUDIO_EXTENSIONS)}")
        total = len(files)
        counter_key = os.path.abspath(folder_path)
        latch_key = ("FolderAudioLoader", counter_key)
        reset_fired = _consume_reset(latch_key, reset_counter)
        if mode == "manual":
            chosen = max(0, min(index, total - 1))
        elif mode == "random":
            chosen = random.randint(0, total - 1)
        else:
            if reset_fired or counter_key not in FolderAudioLoader._counters:
                chosen = max(0, min(index, total - 1))
            else:
                chosen = (FolderAudioLoader._counters[counter_key] + 1) % total
            FolderAudioLoader._counters[counter_key] = chosen
        filename = files[chosen]
        filepath = os.path.join(folder_path, filename)
        waveform, sample_rate = _load_audio_file(filepath)
        waveform = waveform.unsqueeze(0)
        audio = {"waveform": waveform, "sample_rate": int(sample_rate)}
        reset_str = " [RESET FIRED]" if reset_fired else ""
        print(f"[FolderAudioLoader]{reset_str} ({mode}) Loaded [{chosen + 1}/{total}] {filename} @ {sample_rate}Hz, shape={tuple(waveform.shape)}")
        return (audio, filename, chosen, total)

# Assuming _clean_path, _load_audio_file, _save_audio_file are defined elsewhere
# I will assume they exist and are valid.

def _snap_ltx_frame_count(frame_count, prefix):
    requested = max(1, int(frame_count))
    n = max(0, int(round((requested - 1) / 8.0)))
    valid_frames = 8 * n + 1
    if valid_frames != requested:
        print(f"[{prefix}] WARNING: ltx_frame_count {requested} is not 8n+1. "
              f"Snapped to {valid_frames}. Use that same frame count in EmptyLTXVLatentVideo.")
    return valid_frames

def _ltx_effective_frames(frame_count, overlap_frames):
    overlap = max(0, int(overlap_frames))
    return max(1, int(frame_count) - overlap), overlap

def _ltx_boundary_sample(boundary_index, effective_frames, fps, sample_rate):
    # Compute every boundary from zero so fractional samples cannot drift clip by clip.
    numerator = int(boundary_index) * int(effective_frames) * int(sample_rate)
    denominator = int(fps)
    return int((2 * numerator + denominator) // (2 * denominator))

class AudioSplitter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "output_folder": ("STRING", {"default": "", "multiline": False, "placeholder": "C:/path/to/output/folder (will be created)"}),
                "chunk_seconds": ("FLOAT", {"default": 10.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "Clip length in seconds. ONLY used when ltx_align is OFF (transcription / editing passes). When ltx_align is ON this is ignored and ltx_frame_count drives the length instead."}),
                "filename_prefix": ("STRING", {"default": "clip", "multiline": False}),
                "output_format": (["wav", "flac"], {"default": "wav"}),
                "drop_last_if_shorter_than": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
                "ltx_align_enabled": ("BOOLEAN", {"default": True, "tooltip": "ON: cut from ltx_frame_count / ltx_fps timing and ignore chunk_seconds. Leave ltx_overlap_frames at 0 when full rendered clips are placed end-to-end in an editor."}),
                "ltx_fps": ("INT", {"default": 24, "min": 1, "max": 120, "tooltip": "MUST equal the fps you set in EmptyLTXVLatentVideo / LTXV Empty Latent Audio. LTX-2 has no fixed fps — 24/25/30 are all valid, whatever you pick in the latent node. If this and the latent node disagree, the lips drift fast. Rendering 489 frames at 24fps? Set this to 24."}),
                "silence_cut_enabled": ("BOOLEAN", {"default": False, "tooltip": "Cut at the closest silence before the chunk_seconds limit. Clips never exceed chunk_seconds. NOTE: when on, silence-snapped clips will be SHORTER than the LTX-aligned target, so they won't match LTX frame counts. Use silence cutting for transcription/editing passes, not for the LTX pipeline."}),
                "silence_search_window_sec": ("FLOAT", {"default": 1.5, "min": 0.05, "max": 30.0, "step": 0.05, "tooltip": "How far BACK from the chunk_seconds limit to look for silence. Larger = more variable clip lengths but better silence matches."}),
                "silence_threshold_db": ("FLOAT", {"default": -35.0, "min": -60.0, "max": -6.0, "step": 0.5, "tooltip": "Silence threshold in dB below peak. -35 to -40 for speech, -45 for music with quiet breaks. Less negative = looser (more silences flagged); more negative = stricter."}),
                "ltx_frame_count": ("INT", {"default": 489, "min": 1, "max": 100000, "tooltip": "THE source of truth when ltx_align is on. Type the EXACT frame count you put in EmptyLTXVLatentVideo (must be 8n+1, e.g. 121, 249, 489). This same number comes out the ltx_frame_count OUTPUT. Wire that output into EmptyLTXVLatentVideo so the video length is driven by one number. Non-8n+1 values are snapped to the nearest valid count and reported."}),
                "ltx_overlap_frames": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "Frames intentionally removed or overlapped when assembling clips. Use 0 when every 489-frame clip is placed end-to-end in Resolve. Only use 1 if you also remove or overlap one video frame at every join."}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("output_folder", "clip_count", "ltx_frame_count")
    FUNCTION = "split_audio"
    CATEGORY = "Norfmare/audio"
    OUTPUT_NODE = True

    def split_audio(self, output_folder, chunk_seconds, filename_prefix, output_format,
                    drop_last_if_shorter_than, ltx_align_enabled, ltx_fps,
                    silence_cut_enabled, silence_search_window_sec,
                    silence_threshold_db, ltx_frame_count=489, ltx_overlap_frames=0, audio=None):
        output_folder = _clean_path(output_folder)
        if not output_folder:
            raise ValueError("output_folder is empty")
        if audio is None:
            raise ValueError("No AUDIO input wired.")

        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if waveform.dim() == 3:
            waveform = waveform[0]

        os.makedirs(output_folder, exist_ok=True)
        total_samples = waveform.shape[-1]
        chunk_samples = int(round(chunk_seconds * sample_rate))
        drop_samples = int(round(drop_last_if_shorter_than * sample_rate))
        if chunk_samples <= 0:
            raise ValueError("chunk_seconds must be greater than zero")

        # --- LTX frame alignment ---
        # LTX renders 8n+1 frames. A full 489-frame file placed end-to-end in an editor
        # advances by all 489 frames. overlap_frames is only for workflows that also
        # remove or overlap video frames at each join. Boundaries are computed from the
        # absolute clip index so sample rounding cannot accumulate into visible drift.
        ltx_frame_count = int(ltx_frame_count)
        ltx_effective_frames = None
        ltx_target_duration = None
        if ltx_align_enabled:
            if ltx_fps <= 0:
                raise ValueError("ltx_fps must be greater than zero")
            ltx_frame_count = _snap_ltx_frame_count(ltx_frame_count, "AudioSplitter")
            ltx_effective_frames, ltx_overlap_frames = _ltx_effective_frames(ltx_frame_count, ltx_overlap_frames)
            ltx_target_duration = ltx_effective_frames / ltx_fps
            chunk_samples = max(1, int(round(ltx_target_duration * sample_rate)))
            print(f"[AudioSplitter] LTX alignment: render {ltx_frame_count} frames @ {ltx_fps}fps, "
                  f"advance {ltx_effective_frames} frame intervals "
                  f"(overlap {ltx_overlap_frames}) = {ltx_target_duration:.6f}s per clip. "
                  f"chunk_seconds ({chunk_seconds}) ignored. "
                  f"Wire the ltx_frame_count output -> EmptyLTXVLatentVideo.")

        # --- Build sorted array of silent sample positions ---
        silent_samples = np.array([], dtype=np.int64)
        if silence_cut_enabled:
            mono = waveform
            if mono.shape[0] > 1:
                mono = mono.mean(dim=0, keepdim=True)
            mono_np = mono.squeeze(0).detach().cpu().numpy().astype(np.float32)

            frame_len = max(1, int(0.02 * sample_rate))  # 20ms
            hop_len = max(1, int(0.01 * sample_rate))    # 10ms

            if len(mono_np) >= frame_len:
                frames = np.lib.stride_tricks.sliding_window_view(mono_np, frame_len)[::hop_len]
                rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
                rms_safe = np.maximum(rms, 1e-10)

                peak_rms = float(np.max(rms_safe))
                median_rms = float(np.median(rms_safe))
                min_rms = float(np.min(rms_safe))

                threshold_linear = peak_rms * (10.0 ** (silence_threshold_db / 20.0))

                silent_idx = np.where(rms < threshold_linear)[0]
                silent_samples = (silent_idx * hop_len + frame_len).astype(np.int64)
                silent_samples = np.clip(silent_samples, 0, total_samples)
                silent_samples.sort()

                peak_db = 20.0 * np.log10(peak_rms) if peak_rms > 0 else -120.0
                median_db = 20.0 * np.log10(median_rms) if median_rms > 0 else -120.0
                min_db = 20.0 * np.log10(min_rms) if min_rms > 0 else -120.0
                pct_silent = 100.0 * len(silent_idx) / len(rms)

                print(f"[AudioSplitter] RMS stats over {len(rms)} frames:")
                print(f"  peak:    {peak_db:6.1f} dB  ({peak_rms:.5f})")
                print(f"  median:  {median_db:6.1f} dB  ({median_rms:.5f})")
                print(f"  min:     {min_db:6.1f} dB  ({min_rms:.5f})")
                print(f"  threshold: {silence_threshold_db:.1f} dB below peak = {threshold_linear:.5f}")
                print(f"  -> {len(silent_idx)} silent frames ({pct_silent:.1f}% of audio)")

                if len(silent_idx) == 0:
                    print(f"[AudioSplitter]   WARNING: no silence found. Try a LESS negative "
                          f"silence_threshold_db (e.g. -25 or -20). Your quietest frame is "
                          f"{min_db - peak_db:.1f} dB below peak.")
                elif pct_silent > 50:
                    print(f"[AudioSplitter]   WARNING: {pct_silent:.0f}% of frames marked silent. "
                          f"Try a MORE negative silence_threshold_db (e.g. -40 or -45).")

        # --- Walk forward and place cuts ---
        cuts = []
        if silence_cut_enabled and len(silent_samples) > 0:
            search_samples = max(1, int(silence_search_window_sec * sample_rate))
            pos = 0
            while pos < total_samples:
                target = pos + chunk_samples
                if target >= total_samples:
                    cuts.append(total_samples)
                    break
                lo = max(pos + 1, target - search_samples)
                hi = target
                left = np.searchsorted(silent_samples, lo, side="left")
                right = np.searchsorted(silent_samples, hi, side="right")
                if right > left:
                    cut = int(silent_samples[right - 1])
                    print(f"[AudioSplitter]   cut at {cut/sample_rate:.3f}s (silence, "
                          f"{(target - cut)/sample_rate:.3f}s before the {chunk_samples/sample_rate:.3f}s limit)")
                else:
                    cut = target
                    print(f"[AudioSplitter]   cut at {cut/sample_rate:.3f}s (no silence in window, hard cut)")
                cuts.append(cut)
                pos = cut
        else:
            if ltx_align_enabled:
                n = max(1, int(math.ceil((total_samples * ltx_fps) / (ltx_effective_frames * sample_rate))))
                cuts = [
                    min(_ltx_boundary_sample(i + 1, ltx_effective_frames, ltx_fps, sample_rate), total_samples)
                    for i in range(n)
                ]
            else:
                n = max(1, (total_samples + chunk_samples - 1) // chunk_samples)
                cuts = [min((i + 1) * chunk_samples, total_samples) for i in range(n)]

        cuts = sorted(set(cuts))

        # --- Write clips ---
        pad_width = max(2, len(str(len(cuts))))
        saved = []
        for i in range(len(cuts)):
            start = cuts[i - 1] if i > 0 else 0
            end = cuts[i]
            if end <= start:
                continue
            chunk = waveform[..., start:end]

            if i == len(cuts) - 1 and chunk.shape[-1] < drop_samples:
                print(f"[AudioSplitter] Dropping final clip - {chunk.shape[-1]/sample_rate:.2f}s "
                      f"below threshold {drop_last_if_shorter_than:.2f}s")
                continue

            clip_number = str(i + 1).zfill(pad_width)
            filename = f"{clip_number}_{filename_prefix}.{output_format}"
            out_path = os.path.join(output_folder, filename)
            _save_audio_file(out_path, chunk, sample_rate)
            saved.append((filename, (end - start) / sample_rate))

        ltx_info = (f" | LTX: render {ltx_frame_count} frames @ {ltx_fps}fps, "
                    f"advance {ltx_effective_frames} frames"
                    if ltx_align_enabled else "")
        silence_info = (f" | Silence cutting: ON (window {silence_search_window_sec}s, threshold {silence_threshold_db} dB)"
                        if silence_cut_enabled else " | Silence cutting: OFF")

        print(f"[AudioSplitter] Saved {len(saved)} clips to {output_folder}")
        print(f"  Source: AUDIO input ({total_samples/sample_rate:.2f}s @ {sample_rate}Hz)")
        limit_seconds = ltx_target_duration if ltx_align_enabled and ltx_target_duration is not None else chunk_samples / sample_rate
        print(f"  Limit: {limit_seconds:.4f}s{ltx_info}{silence_info}")
        for fname, dur in saved:
            print(f"  - {fname}: {dur:.4f}s")

        return (output_folder, len(saved), ltx_frame_count)

class TimecodedTranscribe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "chunk_duration": ("INT", {"default": 20, "min": 1, "max": 120, "step": 1, "tooltip": "Seconds per chunk. Match this to your video clip length."}),
                "model_size": (["tiny", "base", "small", "medium", "large-v3"], {"default": "large-v3"}),
                "language": ("STRING", {"default": "en", "tooltip": "ISO 639-1 code (e.g. 'en', 'no'). Leave blank to autodetect."}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "compute_type": (["int8", "int8_float16", "float16", "float32"], {"default": "int8_float16", "tooltip": "int8_float16 is the sweet spot on a 5070: ~2GB VRAM, fast."}),
                "vad_filter": ("BOOLEAN", {"default": True, "tooltip": "Skip silences during transcription. Off = chunks follow wall-clock time of the file."}),
            },
            "optional": {
                "audio_path_override": ("STRING", {"default": "", "tooltip": "Optional: pass a file path directly instead of an AUDIO input."}),
            },
        }
    RETURN_TYPES = ("LIST", "INT", "STRING", "LIST", "INT")
    RETURN_NAMES = ("chunked_transcripts", "num_chunks", "full_transcript", "word_data", "chunk_duration_used")
    FUNCTION = "transcribe"
    CATEGORY = "Norfmare/audio"
    def transcribe(self, audio, chunk_duration, model_size, language, device, compute_type, vad_filter, audio_path_override=""):
        audio_input = audio_path_override.strip() if audio_path_override and audio_path_override.strip() else audio
        audio_array = _audio_to_mono_16k_numpy(audio_input)
        if device == "cuda" and torch.cuda.is_available(): torch.cuda.empty_cache()
        model = _get_whisper_model(model_size, device, compute_type)
        lang = language.strip() if language and language.strip() else None
        segments, info = model.transcribe(audio_array, language=lang, word_timestamps=True, vad_filter=vad_filter, vad_parameters={"min_silence_duration_ms": 300} if vad_filter else None, beam_size=5)
        words = []; full_text_parts = []
        for seg in segments:
            full_text_parts.append(seg.text)
            if seg.words:
                for w in seg.words:
                    if w.start is None or w.end is None: continue
                    words.append({"text": w.word, "start": float(w.start), "end": float(w.end)})
        full_transcript = "".join(full_text_parts).strip()
        if not words:
            print("[TimecodedTranscribe] No words detected."); return ([], 0, full_transcript, [], int(chunk_duration))
        total_duration = float(getattr(info, "duration", 0.0)) or words[-1]["end"]
        num_chunks = max(1, math.ceil(total_duration / chunk_duration))
        chunks = ["" for _ in range(num_chunks)]
        for w in words:
            idx = int(w["start"] // chunk_duration)
            if idx >= num_chunks: idx = num_chunks - 1
            chunks[idx] += w["text"]
        chunks = [c.strip() for c in chunks]
        print(f"[TimecodedTranscribe] {total_duration:.1f}s -> {num_chunks} chunks of {chunk_duration}s, {len(words)} words")
        for i, c in enumerate(chunks):
            preview = c[:80] + ("..." if len(c) > 80 else ""); print(f"  [{i:02d}] {preview}")
        return (chunks, num_chunks, full_transcript, words, int(chunk_duration))

class PickChunk:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"chunked_transcripts": ("LIST",), "index": ("INT", {"default": 0, "min": 0, "max": 9999})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("chunk_text",)
    FUNCTION = "pick"
    CATEGORY = "Norfmare/audio"
    def pick(self, chunked_transcripts, index):
        if not chunked_transcripts: return ("",)
        first = chunked_transcripts[0]
        if isinstance(first, dict):
            raise TypeError("PickChunk.chunked_transcripts is the wrong type.\nExpected: a list of strings (the 'chunked_transcripts' output of TimecodedTranscribe).\nGot: list of word dicts. Rewire to the 'chunked_transcripts' output (top one).")
        idx = max(0, min(index, len(chunked_transcripts) - 1))
        return (chunked_transcripts[idx],)

class FormatChunks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "chunked_transcripts": ("LIST",),
            "chunk_duration": ("INT", {"default": 20, "min": 1, "max": 120, "step": 1, "forceInput": True, "tooltip": "Wire from TimecodedTranscribe.chunk_duration_used."}),
            "format": (["mm:ss", "hh:mm:ss", "seconds"], {"default": "mm:ss", "tooltip": "Timecode format. mm:ss for short clips, hh:mm:ss for long, seconds for raw numbers."}),
        }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("formatted_text",)
    FUNCTION = "format"
    CATEGORY = "Norfmare/audio"
    def format(self, chunked_transcripts, chunk_duration, format):
        if not chunked_transcripts: return ("",)
        first = chunked_transcripts[0]
        if isinstance(first, dict):
            raise TypeError("FormatChunks.chunked_transcripts is the wrong type.\nExpected: a list of strings (the 'chunked_transcripts' output of TimecodedTranscribe).\nGot: list of word dicts (probably the 'word_data' output by mistake).\nFix: rewire to TimecodedTranscribe's 'chunked_transcripts' output (top one).")
        lines = []
        for i, chunk in enumerate(chunked_transcripts):
            t = i * chunk_duration
            if format == "mm:ss": tc = f"{t // 60:02d}:{t % 60:02d}"
            elif format == "hh:mm:ss": tc = f"{t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}"
            else: tc = f"{t:>5d}s"
            text = chunk.strip() if chunk else "(silence)"
            lines.append(f"[{tc}] {text}")
        return ("\n\n".join(lines),)

class ExportMarkup:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"word_data": ("LIST",), "filename": ("STRING", {"default": "transcript_markup"})}}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("marked_up_text", "saved_file_path")
    FUNCTION = "export"
    CATEGORY = "Norfmare/audio"
    OUTPUT_NODE = True
    def export(self, word_data, filename):
        if not word_data: print("[ExportMarkup] word_data is empty, nothing to export."); return ("", "")
        first = word_data[0]
        if not isinstance(first, dict) or 'text' not in first:
            raise TypeError("ExportMarkup.word_data is the wrong type.\nExpected: a list of word dicts with 'text', 'start', 'end' (the 'word_data' output of TimecodedTranscribe).\nGot: list of {type(first).__name__} (probably the 'chunked_transcripts' output by mistake).\nFix: rewire ExportMarkup's input to TimecodedTranscribe's 'word_data' output (the bottom one).")
        parts = [f"[{i}]{str(w['text']).strip()}" for i, w in enumerate(word_data)]
        marked_up = " ".join(parts)
        safe_name = re.sub(r'[^\w\-_.]', '_', filename) or "transcript_markup"
        if not safe_name.endswith('.txt'): safe_name += '.txt'
        out_dir = _get_output_dir()
        txt_path = os.path.join(out_dir, safe_name)
        json_path = txt_path[:-4] + '_data.json'
        with open(txt_path, 'w', encoding='utf-8') as f: f.write(marked_up)
        with open(json_path, 'w', encoding='utf-8') as f: json.dump(word_data, f, indent=2, ensure_ascii=False)
        print(f"[ExportMarkup] {len(word_data)} words\n[ExportMarkup] Markup:    {txt_path}\n[ExportMarkup] Word data: {json_path}")
        return (marked_up, txt_path)

class EditableMarkup:
    _last_fresh_seen = {}
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "fresh_markup": ("STRING", {"default": "", "forceInput": True, "tooltip": "Wire from Export Markup's marked_up_text output."}),
            "edited_markup": ("STRING", {"multiline": True, "default": "", "tooltip": "Edit your transcript here. Delete [N]word tokens you don't want. Insert [GAP:N] for silent gaps."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("edited_markup",)
    FUNCTION = "bridge"
    CATEGORY = "Norfmare/audio"
    OUTPUT_NODE = True
    @classmethod
    def IS_CHANGED(cls, fresh_markup, edited_markup, unique_id=None):
        return f"{fresh_markup}|{edited_markup}|{unique_id}"
    def bridge(self, fresh_markup, edited_markup, unique_id=None):
        node_key = str(unique_id) if unique_id is not None else "default"
        last_fresh = EditableMarkup._last_fresh_seen.get(node_key, "")
        widget_norm = (edited_markup or "").strip()
        last_norm = (last_fresh or "").strip()
        fresh_norm = (fresh_markup or "").strip()
        should_refill = False; reason = ""
        if not widget_norm:
            should_refill = True; reason = "widget empty - filling with fresh markup"
        elif widget_norm == last_norm:
            should_refill = True; reason = "widget matches last fresh - refreshing (source likely changed)"
        else:
            reason = "widget has edits - preserving them"
        if should_refill:
            output = fresh_norm
            EditableMarkup._last_fresh_seen[node_key] = fresh_norm
            print(f"[EditableMarkup] {reason}")
            return {"ui": {"text": [output]}, "result": (output,)}
        print(f"[EditableMarkup] {reason}")
        return (edited_markup,)

class ImportMarkup:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"edited_text": ("STRING", {"multiline": True, "default": ""})}, "optional": {"load_from_file": ("STRING", {"default": "", "tooltip": "If set, reads the file instead of using edited_text."})}}
    RETURN_TYPES = ("LIST", "INT", "LIST")
    RETURN_NAMES = ("kept_indices", "num_kept", "edit_plan")
    FUNCTION = "parse"
    CATEGORY = "Norfmare/audio"
    @classmethod
    def IS_CHANGED(cls, edited_text, load_from_file=""):
        if load_from_file and load_from_file.strip():
            try: p = load_from_file.strip(); return f"{p}:{os.path.getmtime(p)}"
            except Exception: pass
        return edited_text
    def parse(self, edited_text, load_from_file=""):
        text = edited_text
        if load_from_file and load_from_file.strip():
            path = _clean_path(load_from_file)
            try:
                with open(path, 'r', encoding='utf-8') as f: text = f.read()
                print(f"[ImportMarkup] Loaded {path}")
            except Exception as e: print(f"[ImportMarkup] Load failed, using inline text. ({e})")
        token_re = re.compile(r'\[(GAP:[\d.]+|\d+)\]', re.IGNORECASE)
        seen_words = set(); edit_plan = []; indices = []
        for m in token_re.finditer(text):
            tok = m.group(1)
            if tok.upper().startswith("GAP:"):
                try: seconds = float(tok.split(":", 1)[1])
                except ValueError: continue
                if seconds <= 0: continue
                edit_plan.append({"type": "gap", "seconds": seconds})
            else:
                idx = int(tok)
                if idx in seen_words: continue
                seen_words.add(idx)
                edit_plan.append({"type": "word", "index": idx})
                indices.append(idx)
        indices.sort()
        gap_count = sum(1 for e in edit_plan if e["type"] == "gap")
        gap_total = sum(e["seconds"] for e in edit_plan if e["type"] == "gap")
        if gap_count: print(f"[ImportMarkup] {len(indices)} words kept, {gap_count} gap(s) totaling {gap_total:.1f}s")
        else: print(f"[ImportMarkup] {len(indices)} words kept")
        return (indices, len(indices), edit_plan)

class SurgicalSlicer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",), "word_data": ("LIST",), "kept_indices": ("LIST",),
            "padding_ms": ("INT", {"default": 50, "min": 0, "max": 500, "tooltip": "Pad each kept span by this many ms on each side."}),
            "refine_window_ms": ("INT", {"default": 100, "min": 0, "max": 300, "tooltip": "Search +-this many ms for the lowest-energy cut point. 0 disables."}),
            "crossfade_ms": ("INT", {"default": 8, "min": 0, "max": 50, "tooltip": "Equal-power crossfade at each splice. 5-10ms is inaudible."}),
            "snap_to_zero_crossing": ("BOOLEAN", {"default": True}),
            "trim_silence": ("BOOLEAN", {"default": True, "tooltip": "Trim long pauses INSIDE kept speech, using the real audio (room tone), not digital silence. Replaces the separate Silence From Words node."}),
            "max_silence_s": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 10.0, "step": 0.05, "tooltip": "Pauses longer than this get shortened. 0.4-0.7s tightens pacing without clipping natural beats."}),
            "keep_silence_ms": ("INT", {"default": 150, "min": 0, "max": 2000, "step": 10, "tooltip": "How much of the real pause to keep when one is shortened. ~120-180ms reads natural."}),
        }, "optional": {
            "load_word_data_from_file": ("STRING", {"default": "", "tooltip": "Optional: path to a *_data.json saved by ExportMarkup. Overrides the word_data input."}),
            "edit_plan": ("LIST", {"tooltip": "Optional: ordered edit plan from ImportMarkup. Includes [GAP:S] silent gaps. Overrides kept_indices when wired."}),
        }}
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("edited_audio",)
    FUNCTION = "slice"
    CATEGORY = "Norfmare/audio"
    def slice(self, audio, word_data, kept_indices, padding_ms, refine_window_ms, crossfade_ms, snap_to_zero_crossing, trim_silence=True, max_silence_s=0.5, keep_silence_ms=150, load_word_data_from_file="", edit_plan=None):
        if load_word_data_from_file and load_word_data_from_file.strip():
            path = _clean_path(load_word_data_from_file)
            try:
                with open(path, 'r', encoding='utf-8') as f: word_data = json.load(f)
                print(f"[SurgicalSlicer] Loaded word_data ({len(word_data)} words) from {path}")
            except Exception as e: print(f"[SurgicalSlicer] File load failed, using input word_data. ({e})")
        if not word_data: raise ValueError("word_data is empty. Connect TimecodedTranscribe or load a JSON file.")
        has_kept = bool(kept_indices); has_plan = bool(edit_plan) and any(e.get("type") == "word" for e in edit_plan)
        if not has_kept and not has_plan: raise ValueError("kept_indices is empty and edit_plan has no kept words. Nothing to keep.")
        first_word = word_data[0]
        if not isinstance(first_word, dict) or 'text' not in first_word:
            raise TypeError("SurgicalSlicer.word_data is the wrong type.\nExpected: a list of word dicts with 'text', 'start', 'end' (the 'word_data' output of TimecodedTranscribe).\nGot: list of {type(first_word).__name__}.\nFix: rewire to TimecodedTranscribe's 'word_data' output (bottom one).")
        if has_kept:
            first_kept = kept_indices[0]
            if not isinstance(first_kept, (int,)) or isinstance(first_kept, bool):
                raise TypeError(f"SurgicalSlicer.kept_indices is the wrong type.\nExpected: a list of integers. Got: list of {type(first_kept).__name__}.")
        wf_3d = audio["waveform"]; sr = int(audio["sample_rate"]); wf_2d = wf_3d[0]
        num_channels = wf_2d.shape[0]; total_samples = wf_2d.shape[1]
        if num_channels > 1: mono = wf_2d.mean(dim=0).cpu().numpy().astype(np.float32)
        else: mono = wf_2d[0].cpu().numpy().astype(np.float32)
        multichannel = wf_2d.cpu().numpy().astype(np.float32)
        ops = []
        if edit_plan:
            current_run = []
            for entry in edit_plan:
                if entry.get("type") == "word":
                    idx = int(entry["index"])
                    if current_run and idx == current_run[-1] + 1: current_run.append(idx)
                    else:
                        if current_run: ops.append({"type": "span", "indices": current_run})
                        current_run = [idx]
                elif entry.get("type") == "gap":
                    if current_run: ops.append({"type": "span", "indices": current_run}); current_run = []
                    ops.append({"type": "gap", "seconds": float(entry["seconds"])})
            if current_run: ops.append({"type": "span", "indices": current_run})
        else:
            sorted_kept = sorted(set(int(i) for i in kept_indices))
            current_run = [sorted_kept[0]]
            for idx in sorted_kept[1:]:
                if idx == current_run[-1] + 1: current_run.append(idx)
                else: ops.append({"type": "span", "indices": current_run}); current_run = [idx]
            ops.append({"type": "span", "indices": current_run})
        padding_s = padding_ms / 1000.0; last_word_idx = len(word_data) - 1; segments = []
        keep_silence_s = max(0.0, keep_silence_ms / 1000.0)
        silences_trimmed = 0; silence_removed_s = 0.0

        def _snap(sample):
            return _snap_to_zero_crossing(mono, sample) if snap_to_zero_crossing else sample

        for op in ops:
            if op["type"] == "gap":
                segments.append(np.zeros((num_channels, int(op["seconds"] * sr)), dtype=np.float32)); continue
            span = op["indices"]; first = word_data[span[0]]; last = word_data[span[-1]]
            first_start_sample = int(float(first["start"]) * sr)
            last_end_sample = int(float(last["end"]) * sr)
            # --- outer START cut: refine only OUTWARD, never into the kept word ---
            start_time = max(0.0, float(first["start"]) - padding_s)
            if span[0] > 0 and refine_window_ms > 0:
                s = _find_lowest_energy_sample(mono, sr, start_time, refine_window_ms)
                s = _snap(s)
                s = min(s, first_start_sample)          # clamp: cannot eat the word's onset
            else:
                s = int(start_time * sr)
            # --- outer END cut: refine only OUTWARD, never before the kept word ends ---
            end_time = min(total_samples / sr, float(last["end"]) + padding_s)
            if span[-1] < last_word_idx and refine_window_ms > 0:
                e = _find_lowest_energy_sample(mono, sr, end_time, refine_window_ms)
                e = _snap(e)
                e = max(e, last_end_sample)             # clamp: cannot eat the word's tail
            else:
                e = int(end_time * sr)
            s = max(0, min(s, total_samples - 1)); e = max(s + 1, min(e, total_samples))

            # --- walk internal word gaps; shorten long pauses using REAL audio ---
            cur_s = s
            if trim_silence and len(span) > 1:
                half = keep_silence_s / 2.0
                for k in range(len(span) - 1):
                    wi = word_data[span[k]]; wj = word_data[span[k + 1]]
                    gap = float(wj["start"]) - float(wi["end"])
                    if gap > max_silence_s:
                        cut_a = _snap(min(int((float(wi["end"]) + half) * sr), total_samples))
                        cut_b = _snap(max(int((float(wj["start"]) - half) * sr), 0))
                        if cut_a > cur_s and cut_b > cut_a:
                            seg = multichannel[:, cur_s:cut_a]
                            if seg.shape[1] > 0: segments.append(seg)
                            silences_trimmed += 1
                            silence_removed_s += max(0.0, (cut_b - cut_a) / sr)
                            cur_s = cut_b
            seg = multichannel[:, cur_s:e]
            if seg.shape[1] > 0: segments.append(seg)

        crossfade_samples = int(crossfade_ms / 1000.0 * sr)
        result = _crossfade_concat(segments, crossfade_samples)
        if result is None or result.shape[1] == 0: raise ValueError("Slicer produced empty output.")
        result_tensor = torch.from_numpy(result).float().unsqueeze(0)
        original_dur = total_samples / sr; new_dur = result.shape[1] / sr
        n_spans = sum(1 for o in ops if o["type"] == "span"); n_gaps = sum(1 for o in ops if o["type"] == "gap")
        gap_total = sum(o["seconds"] for o in ops if o["type"] == "gap")
        gap_msg = f", {n_gaps} gap(s) totaling {gap_total:.1f}s" if n_gaps else ""
        sil_msg = f", trimmed {silences_trimmed} pause(s) (~{silence_removed_s:.1f}s)" if silences_trimmed else ""
        print(f"[SurgicalSlicer] {original_dur:.2f}s -> {new_dur:.2f}s ({n_spans} spans, {max(0, len(segments) - 1)} splices{gap_msg}{sil_msg})")
        return ({"waveform": result_tensor, "sample_rate": sr},)

class TTSChunkerNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"multiline": True, "default": ""}),
            "max_new_tokens": ("INT", {"default": 2048, "min": 256, "max": 8192, "tooltip": "Match the value on your Qwen3-TTS Voice Clone node."}),
            "audio_tokens_per_second": ("INT", {"default": 12, "min": 1, "max": 100, "tooltip": "Codec frame rate. Qwen3-TTS-12Hz = 12."}),
            "speaking_rate_wps": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 5.0, "step": 0.1, "tooltip": "Words per second. Conversational ~2.5, fast ~3.2."}),
            "safety_margin": ("FLOAT", {"default": 0.80, "min": 0.40, "max": 1.0, "step": 0.05, "tooltip": "Fraction of the budget to actually use. 0.80 = 20% headroom."}),
        }}
    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("chunk", "chunk_count", "report")
    OUTPUT_IS_LIST = (True, False, False)
    FUNCTION = "chunk"
    CATEGORY = "Norfmare/TTS"
    def chunk(self, text, max_new_tokens, audio_tokens_per_second, speaking_rate_wps, safety_margin, target_chunk_seconds=0):
        text = (text or "").strip()
        if not text: return ([""], 0, "Empty input.")
        token_budget_seconds = (max_new_tokens * safety_margin) / audio_tokens_per_second
        max_seconds = min(token_budget_seconds, target_chunk_seconds) if target_chunk_seconds > 0 else token_budget_seconds
        max_words = max(8, int(max_seconds * speaking_rate_wps))
        sentence_re = re.compile(r'(?<=[.!?…。！？])\s+|\n{2,}')
        sentences = [s.strip() for s in sentence_re.split(text) if s.strip()]
        chunks = []; buf, buf_wc = [], 0
        def flush():
            nonlocal buf, buf_wc
            if buf: chunks.append(" ".join(buf)); buf, buf_wc = [], 0
        for sent in sentences:
            wc = len(sent.split())
            if wc > max_words:
                flush(); clauses = re.split(r'(?<=[,;:—–])\s+', sent); cbuf, cbuf_wc = [], 0
                for cl in clauses:
                    cl_wc = len(cl.split())
                    if cbuf_wc + cl_wc > max_words and cbuf:
                        chunks.append(" ".join(cbuf)); cbuf, cbuf_wc = [cl], cl_wc
                    else: cbuf.append(cl); cbuf_wc += cl_wc
                if cbuf:
                    joined = " ".join(cbuf); words = joined.split()
                    if len(words) > max_words:
                        for i in range(0, len(words), max_words): chunks.append(" ".join(words[i:i + max_words]))
                    else: chunks.append(joined)
                continue
            if buf_wc + wc > max_words and buf: flush()
            buf.append(sent); buf_wc += wc
        flush()
        total_words = sum(len(c.split()) for c in chunks)
        report = f"Chunks: {len(chunks)} | Per-chunk target: {max_seconds:.1f}s (~{max_words} words) | Token budget cap: {token_budget_seconds:.1f}s | Total: {total_words} words ~{total_words / speaking_rate_wps:.1f}s"
        return (chunks, len(chunks), report)

class TTSReferencePoolNorfmare:
    SUPPORTED_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "folder_path": ("STRING", {"default": "input/voice_refs/", "tooltip": "Folder of reference clips (.wav/.flac/.mp3/.ogg/.m4a)."}),
            "count": ("INT", {"default": 1, "min": 1, "max": 4096, "tooltip": "Wire chunk_count from the TTS Chunker here."}),
            "mode": (["shuffle_cycle", "cycle", "random"], {"default": "shuffle_cycle"}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "max_seconds": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 60.0, "step": 0.5, "tooltip": "Trim each clip. 10-15s is plenty for cloning."}),
            "whisper_model": (["tiny", "base", "small", "medium", "large-v3"], {"default": "medium", "tooltip": "Used only when a clip has no sidecar .txt yet."}),
            "whisper_language": (["auto", "en", "no", "nb", "nn"], {"default": "auto", "tooltip": "Force a language for transcription, or auto-detect."}),
        }}
    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("ref_audio", "ref_text", "report")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "build"
    CATEGORY = "Norfmare/tts"
    def _gather(self, folder_path):
        if not os.path.isdir(folder_path): raise ValueError(f"Reference folder not found: {folder_path}")
        files = [];
        for ext in self.SUPPORTED_EXTS:
            files.extend(glob.glob(os.path.join(folder_path, f"*{ext}")))
            files.extend(glob.glob(os.path.join(folder_path, f"*{ext.upper()}")))
        files = sorted(set(files))
        if not files: raise ValueError(f"No supported audio files in {folder_path} (looked for {', '.join(self.SUPPORTED_EXTS)}).")
        return files
    def _load(self, path, max_seconds):
        wav, sr = _load_audio_file(path)
        max_samples = int(max_seconds * sr)
        if wav.shape[-1] > max_samples: wav = wav[..., :max_samples]
        return {"waveform": wav.unsqueeze(0), "sample_rate": int(sr)}
    def _load_text(self, path):
        txt_path = os.path.splitext(path)[0] + ".txt"
        if os.path.isfile(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as f: return f.read().strip()
            except Exception: pass
        return ""
    def _ensure_transcripts(self, paths, whisper_model_size, language):
        missing = [p for p in paths if not os.path.isfile(os.path.splitext(p)[0] + ".txt")]
        if not missing: return
        try: from faster_whisper import WhisperModel
        except ImportError: raise RuntimeError("Auto-transcription requires faster-whisper.\nInstall with: pip install faster-whisper\nOr hand-create sidecar .txt files alongside each clip.")
        print(f"[TTS Reference Pool] Transcribing {len(missing)} new clip(s) with faster-whisper '{whisper_model_size}'...")
        try: model = WhisperModel(whisper_model_size, device="cuda", compute_type="float16")
        except Exception: print("  (CUDA backend unavailable, falling back to CPU)"); model = WhisperModel(whisper_model_size, device="cpu", compute_type="int8")
        lang_arg = None if language == "auto" else language
        for p in missing:
            print(f"  -> {os.path.basename(p)}")
            segments, info = model.transcribe(p, language=lang_arg)
            text = " ".join(s.text.strip() for s in segments).strip()
            txt_path = os.path.splitext(p)[0] + ".txt"
            with open(txt_path, "w", encoding="utf-8") as f: f.write(text)
            snippet = text[:80] + ("..." if len(text) > 80 else ""); print(f"    [{info.language}] {snippet}")
        del model
        try: torch.cuda.empty_cache()
        except Exception: pass
    def build(self, folder_path, count, mode, seed, max_seconds, whisper_model, whisper_language):
        files = self._gather(folder_path)
        self._ensure_transcripts(files, whisper_model, whisper_language)
        n = len(files); rng = random.Random(seed)
        if mode == "cycle": order = [files[i % n] for i in range(count)]
        elif mode == "shuffle_cycle":
            shuffled = files.copy(); rng.shuffle(shuffled)
            order = [shuffled[i % n] for i in range(count)]
        else: order = [rng.choice(files) for _ in range(count)]
        audio_cache, text_cache = {}, {}; out_audio, out_text = [], []
        for p in order:
            if p not in audio_cache:
                audio_cache[p] = self._load(p, max_seconds)
                text_cache[p] = self._load_text(p)
            out_audio.append(audio_cache[p]); out_text.append(text_cache[p])
        print(f"[TTS Reference Pool] Mode={mode} | Seed={seed} | Pool size={n} | Chunks={count}")
        for i, p in enumerate(order, 1):
            txt = text_cache[p]; txt_preview = txt[:50] + ("..." if len(txt) > 50 else "")
            print(f"  Chunk {i:>2}/{count}: {os.path.basename(p)}  | ref_text: \"{txt_preview}\"")
        names = [os.path.basename(p) for p in order]
        preview = " -> ".join(names[:6]) + (" ..." if len(names) > 6 else "")
        missing = sorted({os.path.basename(p) for p in order if not text_cache[p]})
        report = f"Pool: {n} clips in '{folder_path}' | Mode: {mode} | Seed: {seed} | Sequence: {preview}"
        if missing: report += f"\nStill missing transcript .txt for: {', '.join(missing)}"
        return (out_audio, out_text, report)

class TTSAudioCleanupNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",), "ref_audio": ("AUDIO",),
            "mode": (["detect", "fixed", "off"], {"default": "detect", "tooltip": "detect=cross-correlation, fixed=hard trim, off=passthrough"}),
            "max_search_sec": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 30.0, "step": 0.5, "tooltip": "Search window at start of generated audio (detect mode)."}),
            "ref_tail_sec": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 10.0, "step": 0.5, "tooltip": "Use the last N seconds of ref as the fingerprint to match."}),
            "match_threshold": ("FLOAT", {"default": 0.45, "min": 0.10, "max": 0.95, "step": 0.05, "tooltip": "Normalized cross-correlation threshold. Lower=more sensitive."}),
            "fixed_trim_ms": ("INT", {"default": 800, "min": 0, "max": 10000, "step": 50, "tooltip": "Used in fixed mode, OR as fallback if detect finds nothing."}),
            "verbose": ("BOOLEAN", {"default": True}),
        }}
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "clean"
    CATEGORY = "Norfmare/tts"
    def _resample_if_needed(self, wf, src_sr, dst_sr):
        if src_sr == dst_sr: return wf
        try: import torchaudio.functional as F; return F.resample(wf, src_sr, dst_sr)
        except Exception: return None
    def _to_mono_np(self, wf):
        if wf.dim() == 3: wf = wf[0]
        if wf.shape[0] > 1: wf = wf.mean(dim=0, keepdim=True)
        return wf.squeeze(0).detach().cpu().numpy().astype(np.float32)
    def _detect_trim(self, gen_np, ref_np, sr, max_search_sec, ref_tail_sec, threshold):
        try: from scipy.signal import fftconvolve
        except ImportError: return (0, 0.0, "scipy not available")
        ref_tail_n = min(int(ref_tail_sec * sr), len(ref_np))
        if ref_tail_n < int(0.2 * sr): return (0, 0.0, "ref tail too short")
        ref_tail = ref_np[-ref_tail_n:]
        ref_energy = float(np.sqrt((ref_tail ** 2).sum()))
        if ref_energy < 1e-6: return (0, 0.0, "ref tail is silent")
        max_search_n = min(int(max_search_sec * sr), len(gen_np))
        gen_search = gen_np[:max_search_n]
        if len(gen_search) <= ref_tail_n: return (0, 0.0, "gen shorter than ref tail")
        corr = fftconvolve(gen_search, ref_tail[::-1], mode="valid")
        gen_sq = gen_search.astype(np.float64) ** 2
        cs = np.concatenate([[0.0], np.cumsum(gen_sq)])
        win_sq = cs[ref_tail_n:] - cs[:-ref_tail_n]
        win_energy = np.sqrt(np.maximum(win_sq, 1e-12))
        ncc = corr / (ref_energy * win_energy + 1e-12)
        peak_idx = int(np.argmax(np.abs(ncc)))
        peak_val = float(np.abs(ncc[peak_idx]))
        if peak_val < threshold: return (0, peak_val, f"NCC peak {peak_val:.2f} < {threshold:.2f}")
        trim_samples = peak_idx + ref_tail_n
        return (trim_samples, peak_val, "match")
    def clean(self, audio, ref_audio, mode, max_search_sec, ref_tail_sec, match_threshold, fixed_trim_ms, verbose):
        if mode == "off": return (audio,)
        gen_wf = audio["waveform"]; gen_sr = int(audio["sample_rate"])
        if mode == "fixed":
            trim_n = int(fixed_trim_ms * gen_sr / 1000)
            if 0 < trim_n < gen_wf.shape[-1]:
                cleaned = gen_wf[..., trim_n:]
                if verbose: print(f"[TTS Cleanup] Fixed trim: {fixed_trim_ms}ms")
                return ({"waveform": cleaned, "sample_rate": gen_sr},)
            return (audio,)
        ref_wf = ref_audio["waveform"]; ref_sr = int(ref_audio["sample_rate"])
        if ref_sr != gen_sr:
            r = self._resample_if_needed(ref_wf, ref_sr, gen_sr)
            if r is None:
                if verbose: print(f"[TTS Cleanup] Cannot resample ref {ref_sr}->{gen_sr}, skipping.")
                return (audio,)
            ref_wf = r
        gen_np = self._to_mono_np(gen_wf); ref_np = self._to_mono_np(ref_wf)
        trim_n, ncc, info = self._detect_trim(gen_np, ref_np, gen_sr, max_search_sec, ref_tail_sec, match_threshold)
        if trim_n > 0 and trim_n < gen_wf.shape[-1]:
            cleaned = gen_wf[..., trim_n:]
            trim_ms = (trim_n / gen_sr) * 1000
            if verbose: print(f"[TTS Cleanup] Leak detected, trimmed {trim_ms:.0f}ms (NCC={ncc:.2f})")
            return ({"waveform": cleaned, "sample_rate": gen_sr},)
        if fixed_trim_ms > 0:
            fb_n = int(fixed_trim_ms * gen_sr / 1000)
            if 0 < fb_n < gen_wf.shape[-1]:
                cleaned = gen_wf[..., fb_n:]
                if verbose: print(f"[TTS Cleanup] No leak detected ({info}). Fallback trim: {fixed_trim_ms}ms")
                return ({"waveform": cleaned, "sample_rate": gen_sr},)
        if verbose: print(f"[TTS Cleanup] No trim ({info}).")
        return (audio,)

class TTSChunkProgressNorfmare:
    _state = {}
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "total": ("INT", {"default": 1, "min": 1, "max": 4096, "tooltip": "Wire chunk_count from the TTS Chunker here."}),
            "label": ("STRING", {"default": "TTS", "tooltip": "Tag prefix for log lines and partial filenames."}),
            "save_partials": ("BOOLEAN", {"default": True, "tooltip": "Save each chunk to disk as it completes. Cancel-safe."}),
            "partials_folder": ("STRING", {"default": "output/tts_partials/", "tooltip": "Where to write per-chunk WAVs. Each run gets a timestamped subfolder."}),
        }}
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "tick"
    CATEGORY = "Norfmare/tts"
    def tick(self, audio, total, label, save_partials, partials_folder):
        import time; import datetime
        key = (label, int(total)); st = TTSChunkProgressNorfmare._state.get(key); now = time.time()
        if st is None or st["count"] >= st["total"]:
            run_id = datetime.datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S")
            st = {"count": 0, "total": int(total), "t0": now, "t_last": now, "run_id": run_id}
            TTSChunkProgressNorfmare._state[key] = st
            print(f"[{label}] Starting: {total} chunk(s) queued. Run id: {run_id}")
            if save_partials:
                run_folder = os.path.join(partials_folder, f"{label}_{run_id}")
                try: os.makedirs(run_folder, exist_ok=True); print(f"[{label}] Saving partials to: {run_folder}")
                except Exception as e: print(f"[{label}] WARNING: could not create partials folder: {e}")
        st["count"] += 1; idx = st["count"]; chunk_dt = now - st["t_last"]; elapsed = now - st["t0"]
        avg = elapsed / idx; remaining = max(0, st["total"] - idx); eta = avg * remaining; st["t_last"] = now
        if save_partials:
            try:
                run_folder = os.path.join(partials_folder, f"{label}_{st['run_id']}")
                chunk_path = os.path.join(run_folder, f"chunk_{idx:03d}.wav")
                wf = audio["waveform"]
                if wf.dim() == 3: wf = wf[0]
                _save_audio_file(chunk_path, wf, audio["sample_rate"])
            except Exception as e: print(f"[{label}] WARNING: failed to save chunk {idx}: {e}")
        print(f"[{label}] Chunk {idx}/{st['total']} done | this: {chunk_dt:5.1f}s | avg: {avg:5.1f}s | elapsed: {elapsed:6.1f}s | ETA: {eta:5.0f}s")
        if idx >= st["total"]:
            try:
                wf = audio["waveform"]; sr = audio["sample_rate"]; this_dur = wf.shape[-1] / sr
                print(f"[{label}] All {st['total']} chunks complete in {elapsed:.1f}s ({elapsed/60:.1f} min). Last chunk: {this_dur:.1f}s of audio.")
            except Exception: print(f"[{label}] All {st['total']} chunks complete in {elapsed:.1f}s.")
            TTSChunkProgressNorfmare._state.pop(key, None)
        return (audio,)

class AudioConcatenateNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",), "gap_ms": ("INT", {"default": 200, "min": 0, "max": 5000, "step": 25, "tooltip": "Silence between chunks. 150–250ms reads natural."})}}
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    INPUT_IS_LIST = True
    FUNCTION = "concatenate"
    CATEGORY = "Norfmare/TTS"
    def concatenate(self, audio, gap_ms):
        gap_ms = gap_ms[0] if isinstance(gap_ms, list) else gap_ms
        if not audio: raise ValueError("AudioConcatenateNorfmare received no audio.")
        sr = audio[0]["sample_rate"]; waves = []
        for i, a in enumerate(audio):
            if a["sample_rate"] != sr: raise ValueError(f"Sample rate mismatch on chunk {i}: {a['sample_rate']} vs {sr}. Resample upstream before concatenating.")
            w = a["waveform"]
            if w.dim() == 2: w = w.unsqueeze(0)
            elif w.dim() == 1: w = w.unsqueeze(0).unsqueeze(0)
            waves.append(w)
        max_ch = max(w.shape[1] for w in waves)
        waves = [w.repeat(1, max_ch // w.shape[1], 1) if w.shape[1] < max_ch else w for w in waves]
        ref = waves[0]; gap_samples = int(round(sr * gap_ms / 1000))
        if gap_samples > 0:
            silence = torch.zeros(ref.shape[0], max_ch, gap_samples, dtype=ref.dtype, device=ref.device)
            pieces = [silence]
            for idx, w in enumerate(waves): pieces.append(w) if idx > 0 else pieces.append(w)
            out = torch.cat(pieces, dim=-1)
        else: out = torch.cat(waves, dim=-1)
        total_seconds = out.shape[-1] / sr
        report = f"Joined {len(waves)} chunks → {total_seconds:.2f}s @ {sr}Hz, {max_ch}ch, gap {gap_ms}ms"
        return ({"waveform": out, "sample_rate": sr}, report)

class SilenceFromWordsNorfmare:
    """Auto-removes long pauses by splitting the run at over-threshold gaps.
    Sits between Import Markup and Surgical Slicer. word_data from Timecoded
    Transcribe; edit_plan from Import Markup. Output edit_plan -> Surgical Slicer."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "word_data": ("LIST",),
                "edit_plan": ("LIST",),
                "threshold_s": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 10.0, "step": 0.05,
                    "tooltip": "Pauses LONGER than this (between two kept, consecutive words) get cut. 0.5-0.8s tightens pacing without clipping natural beats."}),
                "keep_ms": ("INT", {"default": 120, "min": 10, "max": 2000, "step": 10,
                    "tooltip": "Silence left where a pause was removed. ~100-150ms reads natural; lower = tighter."}),
            }
        }
    RETURN_TYPES = ("LIST", "INT")
    RETURN_NAMES = ("edit_plan", "cuts")
    FUNCTION = "trim"
    CATEGORY = "Norfmare/audio"
    def trim(self, word_data, edit_plan, threshold_s, keep_ms):
        if not edit_plan:
            print("[SilenceFromWords] edit_plan is empty, passing through."); return (edit_plan, 0)
        if not word_data:
            print("[SilenceFromWords] word_data is empty, passing through."); return (edit_plan, 0)
        first = word_data[0]
        if not isinstance(first, dict) or "start" not in first or "end" not in first:
            raise TypeError("SilenceFromWords.word_data is the wrong type.\nExpected: list of word dicts with 'text','start','end' (the 'word_data' output of Timecoded Transcribe).\nFix: wire Timecoded Transcribe's 'word_data' output here.")
        keep_s = keep_ms / 1000.0; n = len(word_data)
        new_plan = []; cuts = 0; removed = 0.0; prev_idx = None
        for entry in edit_plan:
            if entry.get("type") == "word":
                idx = int(entry["index"])
                if prev_idx is not None and idx == prev_idx + 1 and 0 <= prev_idx < n and 0 <= idx < n:
                    try: gap = float(word_data[idx]["start"]) - float(word_data[prev_idx]["end"])
                    except (KeyError, TypeError, ValueError): gap = 0.0
                    if gap > threshold_s:
                        new_plan.append({"type": "gap", "seconds": keep_s}); cuts += 1; removed += max(0.0, gap - keep_s)
                new_plan.append(entry); prev_idx = idx
            else:
                new_plan.append(entry); prev_idx = None
        print(f"[SilenceFromWords] {cuts} pause(s) > {threshold_s:.2f}s cut, ~{removed:.1f}s removed, {keep_ms}ms left in each.")
        return (new_plan, cuts)


class ClipTranscriptMapNorfmare:
    """Writes ONE timecoded transcript split at the SAME clip boundaries the Audio
    Splitter uses, so each block lines up 1:1 with a rendered clip and with your
    per-clip prompts. Leave word_data unwired to
    transcribe here, or wire Timecoded Transcribe's word_data output in to skip
    re-transcribing. Use the SAME ltx_frame_count / ltx_fps / ltx_overlap_frames /
    drop_last_if_shorter_than as the Audio Splitter so the clip count matches the
    saved wavs exactly."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "ltx_frame_count": ("INT", {"default": 489, "min": 1, "max": 100000, "tooltip": "EXACT frames per clip - the same number you set on the Audio Splitter / EmptyLTXVLatentVideo. Must be 8n+1; non-conforming values are snapped and reported."}),
                "ltx_fps": ("INT", {"default": 24, "min": 1, "max": 120, "tooltip": "Same fps as the Audio Splitter and EmptyLTXVLatentVideo."}),
                "ltx_overlap_frames": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "Same value as Audio Splitter. Use 0 when full clips are placed end-to-end in Resolve."}),
                "filename": ("STRING", {"default": "clip_transcript_map", "tooltip": "Saved as a single .txt in the ComfyUI output folder."}),
                "timecode_format": (["mm:ss.mmm", "hh:mm:ss.mmm", "seconds"], {"default": "mm:ss.mmm"}),
                "drop_last_if_shorter_than": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1, "tooltip": "Mirror the Audio Splitter's setting so the clip count here matches the saved wavs exactly."}),
                "expected_clips": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "If > 0, warns when the real clip count differs and tells you which frame count would hit your target (e.g. 51 prompts but the audio yields 50 clips)."}),
                "model_size": (["tiny", "base", "small", "medium", "large-v3"], {"default": "large-v3", "tooltip": "Ignored when word_data is wired in."}),
                "language": ("STRING", {"default": "en", "tooltip": "ISO 639-1 code (e.g. 'en', 'no'). Blank = autodetect. Ignored when word_data is wired in."}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "compute_type": (["int8", "int8_float16", "float16", "float32"], {"default": "int8_float16"}),
                "vad_filter": ("BOOLEAN", {"default": True, "tooltip": "Skip silences during transcription. Ignored when word_data is wired in."}),
            },
            "optional": {
                "word_data": ("LIST", {"tooltip": "Optional: wire Timecoded Transcribe's word_data output here to reuse an existing transcription instead of running Whisper again."}),
            },
        }
    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("transcript_map", "saved_file_path", "clip_count")
    FUNCTION = "build_map"
    CATEGORY = "Norfmare/audio"
    OUTPUT_NODE = True

    @staticmethod
    def _fmt(t, mode):
        if mode == "seconds":
            return f"{t:8.3f}s"
        s = int(t)
        ms = int(round((t - s) * 1000))
        if ms == 1000:
            s += 1
            ms = 0
        if mode == "hh:mm:ss.mmm":
            return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}.{ms:03d}"
        return f"{s // 60:02d}:{s % 60:02d}.{ms:03d}"

    def build_map(self, audio, ltx_frame_count, ltx_fps, ltx_overlap_frames, filename, timecode_format,
                  drop_last_if_shorter_than, expected_clips, model_size, language,
                  device, compute_type, vad_filter, word_data=None):
        if ltx_fps <= 0:
            raise ValueError("ltx_fps must be greater than zero")
        if audio is None:
            raise ValueError("No AUDIO input wired.")

        # Source length + rate, so clip windows are computed the SAME way the splitter does.
        wf = audio["waveform"]
        sr = int(audio["sample_rate"])
        if wf.dim() == 3:
            wf = wf[0]
        total_samples = int(wf.shape[-1])
        total_duration = total_samples / sr if sr > 0 else 0.0

        # Clip boundaries identical to AudioSplitter.
        frames = _snap_ltx_frame_count(ltx_frame_count, "ClipTranscriptMap")
        effective_frames, ltx_overlap_frames = _ltx_effective_frames(frames, ltx_overlap_frames)
        if effective_frames <= 0:
            raise ValueError("Computed clip length is zero - check ltx_frame_count / ltx_fps.")
        clip_seconds = effective_frames / ltx_fps
        num_clips = max(1, int(math.ceil((total_samples * ltx_fps) / (effective_frames * sr))))
        bounds = []
        start_sample = 0
        for i in range(num_clips):
            end_sample = min(_ltx_boundary_sample(i + 1, effective_frames, ltx_fps, sr), total_samples)
            bounds.append((start_sample, end_sample))
            start_sample = end_sample

        # Mirror the splitter's drop_last_if_shorter_than so the count matches the saved wavs.
        drop_samples = int(round(drop_last_if_shorter_than * sr))
        if drop_samples > 0 and bounds:
            last_start, last_end = bounds[-1]
            if (last_end - last_start) < drop_samples:
                bounds = bounds[:-1]
                num_clips = len(bounds)
                print(f"[ClipTranscriptMap] Last clip dropped (< {drop_last_if_shorter_than:.2f}s), matching the splitter.")
        if num_clips == 0:
            print("[ClipTranscriptMap] WARNING: no clips after drop_last. Nothing to write.")
            return ("", "", 0)

        # Reuse wired word_data if valid, otherwise transcribe here with the shared helpers.
        words = None
        if word_data and isinstance(word_data, list) and len(word_data) > 0 \
                and isinstance(word_data[0], dict) and "start" in word_data[0]:
            words = word_data
            print(f"[ClipTranscriptMap] Using wired word_data ({len(words)} words), skipping transcription.")
        else:
            print("[ClipTranscriptMap] No word_data wired - transcribing here.")
            audio_array = _audio_to_mono_16k_numpy(audio)
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = _get_whisper_model(model_size, device, compute_type)
            lang = language.strip() if language and language.strip() else None
            segments, _info = model.transcribe(
                audio_array, language=lang, word_timestamps=True, vad_filter=vad_filter,
                vad_parameters={"min_silence_duration_ms": 300} if vad_filter else None, beam_size=5)
            words = []
            for seg in segments:
                if seg.words:
                    for w in seg.words:
                        if w.start is None or w.end is None:
                            continue
                        words.append({"text": w.word, "start": float(w.start), "end": float(w.end)})
            print(f"[ClipTranscriptMap] Transcribed {len(words)} words.")

        # Bucket each word into its clip window by start time (sample-accurate, matches the cuts).
        buckets = [[] for _ in range(num_clips)]
        boundary_ends = np.array([end for _start, end in bounds], dtype=np.int64)
        for w in words:
            try:
                start = float(w["start"])
            except (KeyError, TypeError, ValueError):
                continue
            idx = int(np.searchsorted(boundary_ends, int(start * sr), side="right"))
            if idx < 0:
                idx = 0
            elif idx >= num_clips:
                idx = num_clips - 1
            buckets[idx].append(str(w.get("text", "")))

        # Build the single labeled file.
        pad = max(2, len(str(num_clips)))
        out_lines = [
            f"# Clip transcript map",
            f"# {num_clips} clips | render {frames} frames @ {ltx_fps}fps, "
            f"advance {effective_frames} frames (overlap {ltx_overlap_frames}) = {clip_seconds:.6f}s each "
            f"| source {total_duration:.2f}s @ {sr}Hz",
            "",
        ]
        for i, (s0, s1) in enumerate(bounds):
            t0, t1 = s0 / sr, s1 / sr
            text = "".join(buckets[i]).strip() or "(silence / no speech)"
            num = str(i + 1).zfill(pad)
            out_lines.append(
                f"=== Clip {num} | {self._fmt(t0, timecode_format)} -> {self._fmt(t1, timecode_format)} "
                f"| {(t1 - t0):.3f}s ===")
            out_lines.append(text)
            out_lines.append("")
        transcript_map = "\n".join(out_lines).rstrip() + "\n"

        # Write one .txt to the ComfyUI output folder.
        safe = re.sub(r'[^\w\-_.]', '_', filename) or "clip_transcript_map"
        if not safe.endswith(".txt"):
            safe += ".txt"
        out_dir = _get_output_dir()
        path = os.path.join(out_dir, safe)
        with open(path, "w", encoding="utf-8") as f:
            f.write(transcript_map)
        print(f"[ClipTranscriptMap] {num_clips} clips -> {path}")

        # Help reconcile the prompt/clip count mismatch.
        if expected_clips and expected_clips > 0 and expected_clips != num_clips and total_duration > 0:
            target_seconds = total_duration / expected_clips
            target_advance_frames = round(target_seconds * ltx_fps)
            target_render_frames = target_advance_frames + ltx_overlap_frames
            snap = 8 * max(0, round((target_render_frames - 1) / 8.0)) + 1
            print(f"[ClipTranscriptMap] NOTE: you expected {expected_clips} clips but the audio yields {num_clips} "
                  f"at {clip_seconds:.3f}s/clip. To get ~{expected_clips} clips, aim for ~{target_seconds:.3f}s/clip "
                  f"= ~{target_advance_frames} advance frames (+ overlap {ltx_overlap_frames}) "
                  f"-> snap render frames to 8n+1 = {snap} (set this on BOTH this node and the Audio Splitter).")

        return (transcript_map, path, num_clips)

NODE_CLASS_MAPPINGS = {
    "ClipTranscriptMapNorfmare": ClipTranscriptMapNorfmare,
    "SilenceFromWordsNorfmare": SilenceFromWordsNorfmare,
    "FolderAudioLoader": FolderAudioLoader, "AudioSplitter": AudioSplitter, "TimecodedTranscribe": TimecodedTranscribe,
    "PickChunk": PickChunk, "FormatChunks": FormatChunks, "ExportMarkup": ExportMarkup, "EditableMarkup": EditableMarkup,
    "ImportMarkup": ImportMarkup, "SurgicalSlicer": SurgicalSlicer, "TTSChunkerNorfmare": TTSChunkerNorfmare,
    "TTSReferencePoolNorfmare": TTSReferencePoolNorfmare, "TTSAudioCleanupNorfmare": TTSAudioCleanupNorfmare,
    "TTSChunkProgressNorfmare": TTSChunkProgressNorfmare, "AudioConcatenateNorfmare": AudioConcatenateNorfmare,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ClipTranscriptMapNorfmare": "Clip Transcript Map (Norfmare)",
    "SilenceFromWordsNorfmare": "Silence From Words (Norfmare)",
    "FolderAudioLoader": "Folder Audio Loader (Norfmare)", "AudioSplitter": "Audio Splitter (Norfmare)",
    "TimecodedTranscribe": "Timecoded Transcribe (Norfmare)", "PickChunk": "Pick Chunk (Norfmare)",
    "FormatChunks": "Format Chunks (Norfmare)", "ExportMarkup": "Export Markup (Norfmare)",
    "EditableMarkup": "Editable Markup (Norfmare)", "ImportMarkup": "Import Markup (Norfmare)",
    "SurgicalSlicer": "Surgical Slicer (Norfmare)", "TTSChunkerNorfmare": "TTS Chunker (Norfmare)",
    "TTSReferencePoolNorfmare": "TTS Reference Pool (Norfmare)", "TTSAudioCleanupNorfmare": "TTS Audio Cleanup (Norfmare)",
    "TTSChunkProgressNorfmare": "TTS Chunk Progress (Norfmare)", "AudioConcatenateNorfmare": "Audio Concatenate (Norfmare)",
}
