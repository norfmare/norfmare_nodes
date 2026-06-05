"""
character_router.py  -- module of the norfmare_nodes pack.

Keeps a library of named character reference images and, per shot, outputs only
the characters present (capped, protagonist-first) plus an addressable
"image 1 is ... image 2 is ..." binding string for Flux multi-reference prompts.

Register it in the pack __init__.py the same way as the others:

    from .character_router import (
        NODE_CLASS_MAPPINGS as _CR_CLASSES,
        NODE_DISPLAY_NAME_MAPPINGS as _CR_NAMES,
    )
    NODE_CLASS_MAPPINGS.update(_CR_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_CR_NAMES)
"""

import os
import re
import json
import numpy as np
import torch
from PIL import Image

try:
    import folder_paths  # ComfyUI
    _INPUT_DIR = folder_paths.get_input_directory()
except Exception:
    _INPUT_DIR = None

_PAD = {"white": (255, 255, 255), "grey": (128, 128, 128), "black": (0, 0, 0)}


def _resolve_dir(path):
    """Resolve a library path: absolute, else relative to ComfyUI/input, else cwd."""
    if not path:
        return None
    if os.path.isabs(path):
        return path
    cands = []
    if _INPUT_DIR:
        cands.append(os.path.join(_INPUT_DIR, path))
    cands.append(os.path.abspath(path))
    for c in cands:
        if os.path.isdir(c):
            return c
    return cands[0]


def _load_image_tensor(path, size, pad_rgb):
    """Load -> fit within size -> pad to a square so refs of different sizes batch."""
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), pad_rgb)
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # [1, size, size, 3]


def _blank_tensor(size, pad_rgb):
    arr = np.full((size, size, 3), np.array(pad_rgb, dtype=np.float32) / 255.0, dtype=np.float32)
    return torch.from_numpy(arr).unsqueeze(0)


class CharacterRouterNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "library_path": ("STRING", {"default": "characters", "multiline": False}),
                "selection": ("STRING", {"default": "dorkboy, wizard", "multiline": True}),
                "max_characters": ("INT", {"default": 3, "min": 1, "max": 8}),
                "ref_size": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
            },
            "optional": {
                "manifest_path": ("STRING", {"default": "characters.json", "multiline": False}),
                "auto_tag": ("BOOLEAN", {"default": False}),
                "prompt_text": ("STRING", {"default": "", "multiline": True}),
                "pad_color": (["white", "grey", "black"], {"default": "white"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "INT")
    RETURN_NAMES = ("references", "binding", "names", "count")
    FUNCTION = "route"
    CATEGORY = "Norfmare/Characters"

    # ---------------------------------------------------------------

    def _load_manifest(self, lib_dir, manifest_path):
        """key -> {file, anchor, priority, aliases}. Falls back to a folder scan."""
        manifest = {}
        mpath = None
        if manifest_path:
            mpath = manifest_path if os.path.isabs(manifest_path) else (
                os.path.join(lib_dir, manifest_path) if lib_dir else manifest_path)
        if mpath and os.path.isfile(mpath):
            with open(mpath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for i, (key, v) in enumerate(raw.items()):
                v = v or {}
                k = key.lower()
                manifest[k] = {
                    "file": v.get("file", key + ".png"),
                    "anchor": v.get("anchor", key),
                    "priority": int(v.get("priority", i)),
                    "aliases": [a.lower() for a in v.get("aliases", [])] + [k],
                }
            return manifest
        if lib_dir and os.path.isdir(lib_dir):
            exts = (".png", ".jpg", ".jpeg", ".webp")
            for i, fn in enumerate(sorted(f for f in os.listdir(lib_dir) if f.lower().endswith(exts))):
                k = os.path.splitext(fn)[0].lower()
                manifest[k] = {"file": fn, "anchor": k, "priority": i, "aliases": [k]}
        return manifest

    def _match_keys(self, manifest, text):
        """Keys whose name/alias appears as a whole word in text (for auto_tag)."""
        hits, low = [], text.lower()
        for key, meta in manifest.items():
            for alias in meta["aliases"]:
                if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", low):
                    hits.append(key)
                    break
        return hits

    # ---------------------------------------------------------------

    def route(self, library_path, selection, max_characters, ref_size,
              manifest_path="characters.json", auto_tag=False, prompt_text="",
              pad_color="white"):
        lib_dir = _resolve_dir(library_path)
        manifest = self._load_manifest(lib_dir, manifest_path)
        pad_rgb = _PAD.get(pad_color, (255, 255, 255))

        # 1) which characters are wanted
        if auto_tag and prompt_text.strip():
            wanted = self._match_keys(manifest, prompt_text)
        else:
            wanted = []
            for tok in selection.replace("\n", ",").split(","):
                tok = tok.strip().lower()
                if not tok:
                    continue
                resolved = next((key for key, meta in manifest.items()
                                 if tok == key or tok in meta["aliases"]), None)
                wanted.append(resolved or tok)

        # de-dupe, keep order
        seen = set()
        wanted = [k for k in wanted if not (k in seen or seen.add(k))]

        # 2) order protagonist-first (lowest priority number), then cap
        wanted.sort(key=lambda k: manifest.get(k, {}).get("priority", 9999))
        dropped = wanted[max_characters:]
        chosen = wanted[:max_characters]

        # 3) load + build binding
        tensors, names, binding_parts, missing = [], [], [], []
        for i, key in enumerate(chosen, 1):
            meta = manifest.get(key)
            if not meta:
                missing.append(key)
                continue
            fpath = meta["file"]
            if not os.path.isabs(fpath) and lib_dir:
                fpath = os.path.join(lib_dir, fpath)
            if not os.path.isfile(fpath):
                missing.append(key)
                continue
            tensors.append(_load_image_tensor(fpath, ref_size, pad_rgb))
            names.append(key)
            binding_parts.append(f"image {i} is {meta.get('anchor', key)}")

        references = torch.cat(tensors, dim=0) if tensors else _blank_tensor(ref_size, pad_rgb)
        binding = ". ".join(binding_parts)
        if binding:
            binding += "."

        if missing:
            print(f"[CharacterRouterNorfmare] WARNING missing reference(s): {missing}")
        if dropped:
            print(f"[CharacterRouterNorfmare] capped at {max_characters}; dropped: {dropped}")
        print(f"[CharacterRouterNorfmare] using {len(names)}: {names}")

        return (references, binding, ", ".join(names), len(names))


NODE_CLASS_MAPPINGS = {"CharacterRouterNorfmare": CharacterRouterNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"CharacterRouterNorfmare": "Character Router Norfmare"}
