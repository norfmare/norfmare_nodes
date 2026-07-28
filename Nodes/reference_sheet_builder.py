"""
Reference Sheet Builder (Norfmare)
----------------------------------
For the LTX-2.3 IC-LoRA "Ingredients" workflow.

Same tag-matching brain as CharacterRouterNorfmare, but instead of handing out
separate subject images it TILES the matched character drawings into ONE composite
reference sheet on a black background (no text), then loops that still into a static
video batch (>=121 frames) at the output resolution -- exactly what Ingredients wants.

It also assembles the two-part prompt the model was trained on:

    Reference sheet: <panels listed>

    Generated video: <your action text>

So in the graph you only write the ACTION (naming characters by their bare tags) in the
Prompt Cycler; this node builds the sheet AND the full prompt from it.

Drop this file in your Nodes folder and restart ComfyUI.

Wiring:
    PromptCycler.prompt        -> ReferenceSheetBuilder.prompt_text
    ReferenceSheetBuilder.reference_sheet -> LTXAddVideoICLoRAGuide.image
    ReferenceSheetBuilder.full_prompt     -> (positive) CLIPTextEncode.text
"""

import os
import re
import math
import numpy as np
import torch
from PIL import Image

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


# ----------------------------- tag matching (same rules as the router) -----------------------------

def _list_image_files(folder):
    if not folder or not os.path.isdir(folder):
        return []
    out = []
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(IMG_EXT):
            out.append(f)
    return out


def _collect_tags(folder, prefix):
    """filename (minus prefix, minus extension) -> tag. Returns {tag: full_path}."""
    tags = {}
    prefix_low = (prefix or "").lower()
    for f in _list_image_files(folder):
        stem = os.path.splitext(f)[0]
        low = stem.lower()
        if prefix_low:
            if not low.startswith(prefix_low):
                continue
            tag = stem[len(prefix):]
        else:
            tag = stem
        tag = tag.strip().lower()
        if tag:
            tags[tag] = os.path.join(folder, f)
    return tags


def _first_mention(tag, text_low):
    """Whole-word position of tag in text (underscore<->space tolerant), or None."""
    variants = {tag, tag.replace("_", " "), tag.replace(" ", "_")}
    best = None
    for v in variants:
        if not v:
            continue
        for m in re.finditer(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text_low):
            if best is None or m.start() < best:
                best = m.start()
    return best


def _ordered_matches(tags, text_low):
    """Return tags that appear in the text, ordered by first appearance."""
    hits = []
    for tag in tags:
        pos = _first_mention(tag, text_low)
        if pos is not None:
            hits.append((pos, tag))
    hits.sort(key=lambda x: x[0])
    return [t for _, t in hits]


# ----------------------------- sheet composition -----------------------------

def _grid_dims(n, W, H):
    """cols, rows that maximise the smaller cell dimension (=> biggest panels)."""
    if n <= 1:
        return 1, 1
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        cw, ch = W / cols, H / rows
        score = min(cw, ch)
        if best is None or score > best[0] + 1e-6:
            best = (score, cols, rows)
    return best[1], best[2]


def _load_rgb(path):
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _paste_contain(canvas, img, box):
    """Fit img inside box (x0,y0,x1,y1) preserving aspect, centered, on the black canvas."""
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    iw, ih = img.size
    if iw == 0 or ih == 0:
        return
    scale = min(bw / iw, bh / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = img.resize((nw, nh), Image.LANCZOS)
    px = x0 + (bw - nw) // 2
    py = y0 + (bh - nh) // 2
    canvas.paste(resized, (px, py))


def _compose_sheet(panel_paths, W, H, gap):
    """Tile panel images onto a black WxH canvas. Returns a PIL RGB image."""
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    n = len(panel_paths)
    if n == 0:
        return canvas
    cols, rows = _grid_dims(n, W, H)
    cell_w, cell_h = W // cols, H // rows
    for k, p in enumerate(panel_paths):
        r, c = divmod(k, cols)
        x0 = c * cell_w + gap
        y0 = r * cell_h + gap
        x1 = (c + 1) * cell_w - gap
        y1 = (r + 1) * cell_h - gap
        try:
            _paste_contain(canvas, _load_rgb(p), (x0, y0, x1, y1))
        except Exception as e:
            print(f"[ReferenceSheetBuilder] could not load panel '{p}': {e}")
    return canvas


# ----------------------------- the node -----------------------------

class ReferenceSheetBuilderNorfmare:
    """
    Reads the prompt for character tags, composites the matched drawings into a single
    reference sheet on black, loops it into a >=121-frame static video, and builds the
    two-part 'Reference sheet: / Generated video:' prompt for Ingredients.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_text": ("STRING", {"forceInput": True}),
                "characters_path": ("STRING", {"default": ""}),
                "backgrounds_path": ("STRING", {"default": ""}),
                "sheet_width": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 8}),
                "sheet_height": ("INT", {"default": 448, "min": 64, "max": 4096, "step": 8}),
                "frames": ("INT", {"default": 121, "min": 121, "max": 1025, "step": 1}),
                "max_characters": ("INT", {"default": 4, "min": 1, "max": 8, "step": 1}),
                "include_location": ("BOOLEAN", {"default": True}),
                "char_prefix": ("STRING", {"default": "char_"}),
                "bg_prefix": ("STRING", {"default": "bg_"}),
                "panel_gap": ("INT", {"default": 10, "min": 0, "max": 200, "step": 1}),
                "caption_mode": (["auto", "passthrough"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("reference_sheet", "full_prompt", "names", "report")
    FUNCTION = "build"
    CATEGORY = "Norfmare"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # always re-run so each cycled prompt rebuilds the sheet

    def build(self, prompt_text, characters_path, backgrounds_path, sheet_width,
              sheet_height, frames, max_characters, include_location, char_prefix,
              bg_prefix, panel_gap, caption_mode):

        text = prompt_text or ""
        text_low = text.lower()

        char_tags_all = _collect_tags(characters_path, char_prefix)
        bg_tags_all = _collect_tags(backgrounds_path, bg_prefix)

        matched_chars = _ordered_matches(char_tags_all, text_low)[:max_characters]
        matched_bg = None
        if include_location:
            bg_hits = _ordered_matches(bg_tags_all, text_low)
            if bg_hits:
                matched_bg = bg_hits[0]

        # panels: characters first, location last (bigger character panels carry better)
        panel_paths = [char_tags_all[t] for t in matched_chars]
        if matched_bg:
            panel_paths.append(bg_tags_all[matched_bg])

        W, H = int(sheet_width), int(sheet_height)
        sheet = _compose_sheet(panel_paths, W, H, int(panel_gap))

        # PIL -> float tensor [1,H,W,3] -> repeat to [frames,H,W,3]
        arr = np.asarray(sheet).astype(np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        frame = torch.from_numpy(arr)[None, ...]          # 1,H,W,3
        nframes = max(121, int(frames))
        batch = frame.repeat(nframes, 1, 1, 1).contiguous()  # static video

        # ---- two-part prompt ----
        names = ", ".join(matched_chars) + (f" | bg: {matched_bg}" if matched_bg else "")
        already_two_part = "generated video:" in text_low

        if caption_mode == "passthrough" or already_two_part:
            full_prompt = text.strip()
        else:
            if matched_chars:
                panel_desc = "a reference sheet on a black background with separate character panels: " \
                             + ", ".join(matched_chars)
            else:
                panel_desc = "a reference sheet on a black background"
            if matched_bg:
                panel_desc += f"; and a location panel showing {matched_bg}"
            panel_desc += "."
            full_prompt = f"Reference sheet: {panel_desc}\n\nGenerated video: {text.strip()}"

        report = (
            f"sheet {W}x{H}, {nframes} frames | "
            f"characters [{len(matched_chars)}/{len(char_tags_all)}]: {matched_chars or '-'} | "
            f"location: {matched_bg or '-'} | caption: "
            f"{'passthrough' if (caption_mode=='passthrough' or already_two_part) else 'auto'}"
        )
        if not panel_paths:
            report += "  WARNING: no tags matched -> blank black sheet."
        print(f"[ReferenceSheetBuilder] {report}")

        return (batch, full_prompt, names, report)


NODE_CLASS_MAPPINGS = {"ReferenceSheetBuilderNorfmare": ReferenceSheetBuilderNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"ReferenceSheetBuilderNorfmare": "Reference Sheet Builder (Norfmare)"}
