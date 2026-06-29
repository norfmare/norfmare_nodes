"""
character_router.py  -- module of the norfmare_nodes pack (lives in Nodes/).

Filename-driven reference router for LTX-2.3 MSR.

Two folders, one for characters, one for backgrounds. Drop in as many images as
you like; unique names only. Belt + suspenders categorisation: a file counts as a
character only if it's in the characters folder AND its name starts with
char_prefix; a background only if it's in the backgrounds folder AND starts with
bg_prefix. The filename minus its prefix and extension is the TAG.

The prompt decides the cast. The node scans prompt_text for each tag (whole word,
case-insensitive; underscores also match spaces). Every character tag found is
loaded as a reference -- up to 4, ordered by first mention. Exactly one background
is expected. Outputs four discrete subject slots + one background; unused subject
slots output nothing so MSR's optional inputs 1-4 skip them.

RESOLUTION: set ref_width / ref_height to the SAME width/height as your Licon MSR
node so MSR doesn't resize (and distort) the references a second time. resize_mode:
  pad     - fit the whole drawing inside the frame, letterbox the rest. Never crops.
  crop    - scale to fill the frame, centre-crop the overflow. Fills, may trim edges.
  stretch - force to exactly W x H. Fills, may distort aspect.
pad_color accepts white / grey / black or a hex like #E8731C (match your orange to
hide letterbox bars).
"""

import os
import re
import numpy as np
import torch
from PIL import Image

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
_MAX_SUBJECTS = 4


def _clean_path(p):
    return p.strip().strip('"').strip("'") if p else ""


def _parse_color(s):
    s = (s or "").strip().lower()
    named = {"white": (255, 255, 255), "grey": (128, 128, 128),
             "gray": (128, 128, 128), "black": (0, 0, 0)}
    if s in named:
        return named[s]
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 6:
        try:
            return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            pass
    return (255, 255, 255)


def _list_image_files(folder):
    if not folder or not os.path.isdir(folder):
        return []
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(_IMAGE_EXTS) and os.path.isfile(os.path.join(folder, f))
    )


def _collect_tags(folder, prefix):
    tags, skipped = {}, []
    prefix_low = (prefix or "").lower()
    for f in _list_image_files(folder):
        stem = os.path.splitext(f)[0]
        low = stem.lower()
        if prefix_low:
            if not low.startswith(prefix_low):
                skipped.append(f)
                continue
            tag = stem[len(prefix):]
        else:
            tag = stem
        tag = tag.strip().lower()
        if tag:
            tags[tag] = os.path.join(folder, f)
    return tags, skipped


def _first_mention(tag, text_low):
    best = None
    for variant in {tag, tag.replace("_", " ")}:
        if not variant:
            continue
        m = re.search(r"(?<!\w)" + re.escape(variant) + r"(?!\w)", text_low)
        if m and (best is None or m.start() < best):
            best = m.start()
    return best


def _resize_to(img, w, h, mode, pad_rgb):
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        base = Image.new("RGBA", img.size, pad_rgb + (255,))
        img = Image.alpha_composite(base, img).convert("RGB")
    else:
        img = img.convert("RGB")

    if mode == "stretch":
        out = img.resize((w, h), Image.LANCZOS)
    elif mode == "crop":
        scale = max(w / img.width, h / img.height)
        nw, nh = max(1, round(img.width * scale)), max(1, round(img.height * scale))
        img2 = img.resize((nw, nh), Image.LANCZOS)
        left, top = (nw - w) // 2, (nh - h) // 2
        out = img2.crop((left, top, left + w, top + h))
    else:  # pad (default)
        scale = min(w / img.width, h / img.height)
        nw, nh = max(1, round(img.width * scale)), max(1, round(img.height * scale))
        img2 = img.resize((nw, nh), Image.LANCZOS)
        out = Image.new("RGB", (w, h), pad_rgb)
        out.paste(img2, ((w - nw) // 2, (h - nh) // 2))

    arr = np.asarray(out).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _load(path, w, h, mode, pad_rgb):
    try:
        return _resize_to(Image.open(path), w, h, mode, pad_rgb)
    except Exception as e:
        print(f"[CharacterRouterNorfmare] WARNING could not load {path}: {e}")
        return None


class CharacterRouterNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "characters_path": ("STRING", {"default": "characters", "placeholder": "folder of char_*.png"}),
                "backgrounds_path": ("STRING", {"default": "backgrounds", "placeholder": "folder of bg_*.png"}),
                "prompt_text": ("STRING", {"forceInput": True, "tooltip": "Wire the cycler's active_scenario output here."}),
                "ref_width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8, "tooltip": "Match your MSR node's width."}),
                "ref_height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8, "tooltip": "Match your MSR node's height."}),
            },
            "optional": {
                "resize_mode": (["pad", "crop", "stretch"], {"default": "pad"}),
                "char_prefix": ("STRING", {"default": "char_"}),
                "bg_prefix": ("STRING", {"default": "bg_"}),
                "pad_color": ("STRING", {"default": "white", "tooltip": "white / grey / black or a hex like #E8731C"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING", "STRING", "INT")
    RETURN_NAMES = ("subject_1", "subject_2", "subject_3", "subject_4", "background", "binding", "names", "count")
    FUNCTION = "route"
    CATEGORY = "Norfmare/Characters"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def route(self, characters_path, backgrounds_path, prompt_text, ref_width, ref_height,
              resize_mode="pad", char_prefix="char_", bg_prefix="bg_", pad_color="white"):
        pad_rgb = _parse_color(pad_color)
        char_dir = _clean_path(characters_path)
        bg_dir = _clean_path(backgrounds_path)
        text_low = (prompt_text or "").lower()

        char_tags, char_skipped = _collect_tags(char_dir, char_prefix)
        bg_tags, bg_skipped = _collect_tags(bg_dir, bg_prefix)
        for f in char_skipped:
            print(f"[CharacterRouterNorfmare] WARNING '{f}' in characters folder lacks prefix '{char_prefix}'; skipped")
        for f in bg_skipped:
            print(f"[CharacterRouterNorfmare] WARNING '{f}' in backgrounds folder lacks prefix '{bg_prefix}'; skipped")

        char_hits = []
        for tag, path in char_tags.items():
            pos = _first_mention(tag, text_low)
            if pos is not None:
                char_hits.append((pos, tag, path))
        char_hits.sort(key=lambda x: x[0])
        if len(char_hits) > _MAX_SUBJECTS:
            dropped = [t for _, t, _ in char_hits[_MAX_SUBJECTS:]]
            print(f"[CharacterRouterNorfmare] WARNING {len(char_hits)} characters matched; keeping first {_MAX_SUBJECTS}, dropped: {dropped}")
            char_hits = char_hits[:_MAX_SUBJECTS]

        bg_hits = []
        for tag, path in bg_tags.items():
            pos = _first_mention(tag, text_low)
            if pos is not None:
                bg_hits.append((pos, tag, path))
        bg_hits.sort(key=lambda x: x[0])
        if len(bg_hits) == 0:
            print("[CharacterRouterNorfmare] WARNING no background tag matched this prompt")
        elif len(bg_hits) > 1:
            print(f"[CharacterRouterNorfmare] WARNING {len(bg_hits)} backgrounds matched ({[t for _, t, _ in bg_hits]}); using first: {bg_hits[0][1]}")

        subjects = [None, None, None, None]
        names, binding_parts = [], []
        slot = 0
        for _, tag, path in char_hits:
            tensor = _load(path, ref_width, ref_height, resize_mode, pad_rgb)
            if tensor is None:
                continue
            subjects[slot] = tensor
            names.append(tag)
            binding_parts.append(f"image {slot + 1} is {tag}")
            slot += 1

        background = None
        if bg_hits:
            background = _load(bg_hits[0][2], ref_width, ref_height, resize_mode, pad_rgb)
            if background is not None:
                binding_parts.append(f"image {len(names) + 1} is {bg_hits[0][1]}")

        binding = ". ".join(binding_parts)
        if binding:
            binding += "."

        bg_name = bg_hits[0][1] if (bg_hits and background is not None) else "none"
        print(f"[CharacterRouterNorfmare] characters {len(names)}: {names} | background: {bg_name} | ref {ref_width}x{ref_height} {resize_mode}")

        return (subjects[0], subjects[1], subjects[2], subjects[3], background,
                binding, ", ".join(names), len(names))


NODE_CLASS_MAPPINGS = {"CharacterRouterNorfmare": CharacterRouterNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"CharacterRouterNorfmare": "Character Router Norfmare"}
