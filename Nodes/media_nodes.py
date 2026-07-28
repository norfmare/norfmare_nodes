from .helpers import *

def _parse_specific_clip_numbers(text):
    """Parse a loose list like 'Clip 62, Clip 64, Clip 73' / 'clip_0062' / '62\n64\n73' into [62, 64, 73].
    Splits on commas, semicolons and newlines; takes the trailing integer of each token; tokens without digits are skipped."""
    numbers = []
    for token in re.split(r"[,;\n]+", text or ""):
        token = token.strip()
        if not token: continue
        m = re.search(r"(\d+)\s*$", token)
        if m: numbers.append(int(m.group(1)))
    return numbers

class FolderImageLoader:
    _counters = {}
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "folder_path": ("STRING", {"default": "", "multiline": False, "placeholder": "C:/path/to/image/folder"}),
            "repeat_count": ("INT", {"default": 1, "min": 1, "max": 1000, "step": 1, "tooltip": "How many runs to use the same image before advancing."}),
            "reset_counter": ("BOOLEAN", {"default": False, "tooltip": "Flip OFF -> ON to restart at image #1 on the next run. Fires once per transition."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("image", "filename", "current_index", "total_files", "repeat_position")
    FUNCTION = "load_image"
    CATEGORY = "Norfmare/image"
    @classmethod
    def IS_CHANGED(cls, folder_path, repeat_count, reset_counter): return float("NaN")
    def load_image(self, folder_path, repeat_count, reset_counter):
        folder_path = _clean_path(folder_path)
        if not folder_path: raise ValueError("folder_path is empty")
        if not os.path.isdir(folder_path): raise ValueError(f"Folder not found: {folder_path}")
        files = _list_files(folder_path, IMAGE_EXTENSIONS)
        if not files: raise ValueError(f"No image files found in: {folder_path}\nSupported: {', '.join(IMAGE_EXTENSIONS)}")
        total = len(files); counter_key = os.path.abspath(folder_path); latch_key = ("FolderImageLoader", counter_key)
        reset_fired = _consume_reset(latch_key, reset_counter)
        if reset_fired or counter_key not in FolderImageLoader._counters: image_idx = 0; repeat_idx = 0
        else:
            state = FolderImageLoader._counters[counter_key]; image_idx = state["image_idx"]; repeat_idx = state["repeat_idx"]
            if image_idx >= total: image_idx = 0; repeat_idx = 0
        filename = files[image_idx]; filepath = os.path.join(folder_path, filename)
        image_tensor = _load_image_as_tensor(filepath); repeat_position = repeat_idx + 1
        next_repeat_idx = repeat_idx + 1
        if next_repeat_idx >= repeat_count: next_repeat_idx = 0; next_image_idx = (image_idx + 1) % total
        else: next_image_idx = image_idx
        FolderImageLoader._counters[counter_key] = {"image_idx": next_image_idx, "repeat_idx": next_repeat_idx}
        reset_str = " [RESET FIRED]" if reset_fired else ""
        print(f"[FolderImageLoader]{reset_str} {filename} ({image_idx + 1}/{total}, repeat {repeat_position}/{repeat_count})")
        return (image_tensor, filename, image_idx, total, repeat_position)

class PromptCycler:
    _counters = {}
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompts": ("STRING", {"default": "1. First prompt goes here.\n2. Second prompt.\n3. Third prompt.", "multiline": True, "tooltip": "Numbered prompts. Each starts with 'N.' at the start of a line."}),
            "repeat_count": ("INT", {"default": 1, "min": 1, "max": 1000, "step": 1, "tooltip": "How many runs to use the same prompt before advancing."}),
            "reset_counter": ("BOOLEAN", {"default": False, "tooltip": "Flip OFF -> ON to restart at prompt #1 on the next run. Fires once per transition."}),
        }}
    RETURN_TYPES = ("STRING", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "prompt_number", "current_index", "total_prompts", "repeat_position", "status")
    FUNCTION = "cycle"
    CATEGORY = "Norfmare/text"
    @classmethod
    def IS_CHANGED(cls, prompts, repeat_count, reset_counter): return float("NaN")
    def cycle(self, prompts, repeat_count, reset_counter):
        parsed = _parse_prompts(prompts)
        if not parsed: raise ValueError("No prompts found. Each prompt must start with 'N.' at the beginning of a line.")
        total = len(parsed); import hashlib
        counter_key = hashlib.sha256(prompts.encode("utf-8")).hexdigest()[:16]; latch_key = ("PromptCycler", counter_key)
        reset_fired = _consume_reset(latch_key, reset_counter)
        if reset_fired or counter_key not in PromptCycler._counters: prompt_idx = 0; repeat_idx = 0
        else:
            state = PromptCycler._counters[counter_key]; prompt_idx = state["prompt_idx"]; repeat_idx = state["repeat_idx"]
            if prompt_idx >= total: prompt_idx = 0; repeat_idx = 0
        prompt_number, prompt_text = parsed[prompt_idx]; repeat_position = repeat_idx + 1
        next_repeat_idx = repeat_idx + 1
        if next_repeat_idx >= repeat_count: next_repeat_idx = 0; next_prompt_idx = (prompt_idx + 1) % total
        else: next_prompt_idx = prompt_idx
        PromptCycler._counters[counter_key] = {"prompt_idx": next_prompt_idx, "repeat_idx": next_repeat_idx}
        status = f"prompt {prompt_idx + 1}/{total} (#{prompt_number}) repeat {repeat_position}/{repeat_count}"
        if reset_fired: status = f"[RESET FIRED] {status}"
        print(f"[PromptCycler] {status} -> {prompt_text[:80] + ('...' if len(prompt_text) > 80 else '')}"); return (prompt_text, prompt_number, prompt_idx, total, repeat_position, status)

class PromptRelayCycler:
    _counters = {}
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "clip": ("CLIP",), "latent": ("LATENT",),
            "scenarios": ("STRING", {"default": "# Pixel-frame lengths in each scenario must add up to your total video length.\n1. GLOBAL: A bearded ninja stands on a rooftop at dusk.\n   121: He stands still.\n   121: He turns toward the camera.\n2. GLOBAL: A wizard reads by candlelight.\n   121: Eyes darting.\n   121: He looks up sharply.", "multiline": True, "tooltip": "Multi-shot scenarios. Each starts with 'N. GLOBAL:' followed by '<pixel_length>: <prompt>' lines."}),
            "repeat_count": ("INT", {"default": 1, "min": 1, "max": 1000, "step": 1, "tooltip": "How many runs to use the same scenario before advancing."}),
            "reset_counter": ("BOOLEAN", {"default": False, "tooltip": "Flip OFF -> ON to restart at scenario #1 on the next run. Fires once per transition."}),
            "epsilon": ("FLOAT", {"default": 1e-3, "min": 1e-6, "max": 0.99, "step": 1e-4, "tooltip": "Penalty decay parameter."}),
        }}
    RETURN_TYPES = ("MODEL", "CONDITIONING", "INT", "STRING")
    RETURN_NAMES = ("model", "positive", "total_frames", "active_scenario")
    FUNCTION = "cycle"
    CATEGORY = "Norfmare/text"
    @classmethod
    def IS_CHANGED(cls, model, clip, latent, scenarios, repeat_count, reset_counter, epsilon): return float("NaN")
    def cycle(self, model, clip, latent, scenarios, repeat_count, reset_counter, epsilon):
        if not _PROMPT_RELAY_AVAILABLE:
            raise RuntimeError(f"PromptRelayCycler requires kijai/ComfyUI-PromptRelay to be installed. Import error: {_PROMPT_RELAY_IMPORT_ERROR}")
        parsed = _parse_multishot_scenarios(scenarios)
        if not parsed: raise ValueError("PromptRelayCycler: no valid scenarios parsed. Each scenario must start with 'N. GLOBAL:' and contain at least one segment line.")
        total = len(parsed); import hashlib
        counter_key = hashlib.sha256(scenarios.encode("utf-8")).hexdigest()[:16]; latch_key = ("PromptRelayCycler", counter_key)
        reset_fired = _consume_reset(latch_key, reset_counter)
        if reset_fired or counter_key not in PromptRelayCycler._counters: scenario_idx = 0; repeat_idx = 0
        else:
            state = PromptRelayCycler._counters[counter_key]; scenario_idx = state["scenario_idx"]; repeat_idx = state["repeat_idx"]
            if scenario_idx >= total: scenario_idx = 0; repeat_idx = 0
        scenario = parsed[scenario_idx]; global_prompt = scenario["global"]; local_prompts_str = " | ".join(p for _, p in scenario["segments"])
        segment_lengths_str = ", ".join(str(length) for length, _ in scenario["segments"]); total_frames = sum(length for length, _ in scenario["segments"])
        repeat_position = repeat_idx + 1; next_repeat_idx = repeat_idx + 1
        if next_repeat_idx >= repeat_count: next_repeat_idx = 0; next_scenario_idx = (scenario_idx + 1) % total
        else: next_scenario_idx = scenario_idx
        PromptRelayCycler._counters[counter_key] = {"scenario_idx": next_scenario_idx, "repeat_idx": next_repeat_idx}
        seg_count = len(scenario["segments"]); status = f"scenario {scenario_idx + 1}/{total} (#{scenario['scenario_number']}, {seg_count} segments, {total_frames} pixel frames) repeat {repeat_position}/{repeat_count}"
        if reset_fired: status = f"[RESET FIRED] {status}"
        print(f"[PromptRelayCycler] {status}")
        patched_model, conditioning = _kijai_encode_relay(model, clip, latent, global_prompt, local_prompts_str, segment_lengths_str, epsilon)
        return (patched_model, conditioning, total_frames, global_prompt)

class NumberedImageSaverNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "output_folder": ("STRING", {"default": "norfmare/renders", "multiline": False, "placeholder": "Relative to output/ or absolute"}),
            "filename_prefix": ("STRING", {"default": "frame", "multiline": False}), "format": (["png", "jpg", "webp"], {"default": "png"}),
            "quality": ("INT", {"default": 95, "min": 1, "max": 100, "step": 1, "tooltip": "Used for jpg and webp. Ignored for png."}),
            "pad_width": ("INT", {"default": 4, "min": 1, "max": 10, "step": 1, "tooltip": "Zero-padding for the number."}),
            "start_number": ("INT", {"default": 1, "min": 0, "max": 10 ** 9, "step": 1, "tooltip": "Floor for the next index."}),
            "overwrite": ("BOOLEAN", {"default": False, "tooltip": "If ON, start at start_number every run (may overwrite existing files)."}),
            "reset_counter": ("BOOLEAN", {"default": False, "tooltip": "Flip OFF -> ON to force a single start-at-start_number run. Fires once per transition."}),
        }}
    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("folder", "first_index", "count")
    FUNCTION = "save"
    CATEGORY = "Norfmare/image"
    OUTPUT_NODE = True
    def save(self, images, output_folder, filename_prefix, format, quality, pad_width, start_number, overwrite, reset_counter):
        folder = _resolve_save_folder(output_folder); os.makedirs(folder, exist_ok=True)
        latch_key = ("NumberedImageSaverNorfmare", folder, filename_prefix, format); reset_fired = _consume_reset(latch_key, reset_counter)
        idx = _decide_start_index(folder, filename_prefix, format, start_number, overwrite, reset_fired)
        if images.dim() == 3: images = images.unsqueeze(0)
        batch = int(images.shape[0]); pad_w = max(int(pad_width), len(str(idx + batch - 1)))
        ui_previews = []
        for i in range(batch):
            n = idx + i; filename = f"{filename_prefix}_{str(n).zfill(pad_w)}.{format}"; abs_path = os.path.join(folder, filename)
            pil = _tensor_to_pil(images[i]); _save_pil(pil, abs_path, format, quality)
            preview = _preview_payload_for_file(abs_path)
            if preview: ui_previews.append(preview)
        mode_tag = " [OVERWRITE]" if overwrite else (" [RESET FIRED]" if reset_fired else "")
        first_name = f"{filename_prefix}_{str(idx).zfill(pad_w)}.{format}"; last_name = f"{filename_prefix}_{str(idx + batch - 1).zfill(pad_w)}.{format}"
        range_label = first_name if batch == 1 else f"{first_name} .. {last_name}"
        print(f"[NumberedImageSaver]{mode_tag} Saved {batch} image(s) -> {folder} ({range_label})")
        return {"ui": {"images": ui_previews}, "result": (folder, idx, batch)}

class NumberedVideoSaverNorfmare:
    _specific_counters = {}
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.1}),
            "output_folder": ("STRING", {"default": "norfmare/clips", "multiline": False, "placeholder": "Relative to output/ or absolute"}),
            "filename_prefix": ("STRING", {"default": "clip", "multiline": False}),
            "format": (["mp4", "webm", "mov", "gif"], {"default": "mp4"}),
            "codec": (["auto", "h264", "h265", "vp9", "prores"], {"default": "auto", "tooltip": "'auto' picks h264 for mp4/mov, vp9 for webm."}),
            "crf": ("INT", {"default": 18, "min": 0, "max": 51, "step": 1, "tooltip": "Quality for h264/h265/vp9."}),
            "pix_fmt": (["yuv420p", "yuv444p"], {"default": "yuv420p", "tooltip": "yuv420p is universally playable."}),
            "pad_width": ("INT", {"default": 4, "min": 1, "max": 10, "step": 1}),
            "start_number": ("INT", {"default": 1, "min": 0, "max": 10 ** 9, "step": 1}),
            "overwrite": ("BOOLEAN", {"default": False, "tooltip": "If ON, start at start_number every run."}),
            "reset_counter": ("BOOLEAN", {"default": False, "tooltip": "Flip OFF -> ON to force a single start-at-start_number run. In specific-numbers mode it restarts the list at entry #1."}),
        }, "optional": {
            "audio": ("AUDIO",),
            "use_specific_numbers": ("BOOLEAN", {"default": False, "tooltip": "If ON, ignore auto-numbering and take clip numbers from the list below, one per queued run, in order. Existing files with those numbers are OVERWRITTEN in place (regeneration mode)."}),
            "specific_numbers": ("STRING", {"default": "", "multiline": True, "placeholder": "Clip 62, Clip 64, Clip 73", "tooltip": "Comma-, semicolon- or newline-separated. Each entry's trailing number is used ('Clip 62', 'clip_0062' and '62' all mean 62); entries without a number are skipped. Wraps back to the first entry when exhausted. Editing the list restarts it."}),
        }}
    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("filepath", "filename", "index")
    FUNCTION = "save"
    CATEGORY = "Norfmare/video"
    OUTPUT_NODE = True
    def save(self, images, frame_rate, output_folder, filename_prefix, format, codec, crf, pix_fmt, pad_width, start_number, overwrite, reset_counter, audio=None, use_specific_numbers=False, specific_numbers=""):
        folder = _resolve_save_folder(output_folder); os.makedirs(folder, exist_ok=True)
        latch_key = ("NumberedVideoSaverNorfmare", folder, filename_prefix, format); reset_fired = _consume_reset(latch_key, reset_counter)
        specific_tag = ""
        if use_specific_numbers:
            numbers = _parse_specific_clip_numbers(specific_numbers)
            if not numbers: raise ValueError("use_specific_numbers is ON but no clip numbers could be parsed from specific_numbers. Example: 'Clip 62, Clip 64, Clip 73'.")
            import hashlib
            counter_key = hashlib.sha256(f"{folder}|{filename_prefix}|{format}|{specific_numbers}".encode("utf-8")).hexdigest()[:16]
            pos = 0 if (reset_fired or counter_key not in NumberedVideoSaverNorfmare._specific_counters) else NumberedVideoSaverNorfmare._specific_counters[counter_key]
            if pos >= len(numbers): pos = 0
            idx = numbers[pos]
            NumberedVideoSaverNorfmare._specific_counters[counter_key] = (pos + 1) % len(numbers)
            specific_tag = f" [SPECIFIC {pos + 1}/{len(numbers)}]"
        else:
            idx = _decide_start_index(folder, filename_prefix, format, start_number, overwrite, reset_fired)
        pad_w = max(int(pad_width), len(str(idx)))
        filename = f"{filename_prefix}_{str(idx).zfill(pad_w)}.{format}"; abs_path = os.path.join(folder, filename)
        if use_specific_numbers and os.path.isfile(abs_path): specific_tag += " [REPLACING EXISTING]"
        if images.dim() == 3: images = images.unsqueeze(0)
        frames = _frames_to_uint8_rgb(images); B, H, W, _ = frames.shape
        if B < 1: raise ValueError("NumberedVideoSaver received an empty frame batch.")
        audio_tmp = None
        try:
            if audio is not None and format != "gif": audio_tmp = _save_audio_to_temp_wav(audio)
            encode_time = _encode_video_via_ffmpeg(frames, float(frame_rate), abs_path, fmt=format, codec=codec, crf=crf, pix_fmt=pix_fmt, audio_path=audio_tmp)
        finally:
            if audio_tmp and os.path.isfile(audio_tmp):
                try: os.remove(audio_tmp)
                except Exception: pass
        try: file_size_mb = os.path.getsize(abs_path) / (1024 * 1024)
        except Exception: file_size_mb = 0.0
        duration_s = B / float(frame_rate) if frame_rate > 0 else 0.0
        if use_specific_numbers: mode_tag = specific_tag + (" [RESET FIRED]" if reset_fired else "")
        else: mode_tag = " [OVERWRITE]" if overwrite else (" [RESET FIRED]" if reset_fired else "")
        print(f"[NumberedVideoSaver]{mode_tag} {filename}: {W}x{H}, {B} frames @ {frame_rate:g}fps ({duration_s:.2f}s), {file_size_mb:.1f} MB in {encode_time:.1f}s -> {folder}")
        preview = _preview_payload_for_file(abs_path); ui_payload = {}
        if preview:
            mime_by_ext = {"mp4": "video/mp4", "webm": "video/webm", "mov": "video/quicktime", "gif": "image/gif"}
            preview["format"] = mime_by_ext.get(format, f"video/{format}"); preview["frame_rate"] = float(frame_rate)
            ui_payload = {"gifs": [preview]}
        return {"ui": ui_payload, "result": (abs_path, filename, idx)}

NODE_CLASS_MAPPINGS = {
    "FolderImageLoader": FolderImageLoader, "PromptCycler": PromptCycler, "PromptRelayCycler": PromptRelayCycler,
    "NumberedImageSaverNorfmare": NumberedImageSaverNorfmare, "NumberedVideoSaverNorfmare": NumberedVideoSaverNorfmare,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FolderImageLoader": "Folder Image Loader (Norfmare)", "PromptCycler": "Prompt Cycler (Norfmare)",
    "PromptRelayCycler": "Prompt Relay Cycler (Norfmare)",
    "NumberedImageSaverNorfmare": "Numbered Image Saver (Norfmare)", "NumberedVideoSaverNorfmare": "Numbered Video Saver (Norfmare)",
}