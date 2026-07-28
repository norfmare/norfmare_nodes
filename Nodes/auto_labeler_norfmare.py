"""
auto_labeler_norfmare.py — drop into norfmare_nodes/, the auto-discovery
__init__.py loader will pick it up.

Three nodes:

  PromptFileCyclerNorfmare  reads a numbered "n. prompt" text file, outputs
                            one prompt by index (+ the number, + total count)
  AutoLabelNorfmare         prompt string -> short label like bg_temple_night
                            or char_raccoon_thief
  LabeledImageSaverNorfmare saves the image under that label and keeps a
                            manifest.md / manifest.csv / manifest.json in a
                            folder you choose

Wire: PromptFileCycler -> AutoLabel -> LabeledImageSaver
(or feed AutoLabel from your existing PromptCycler string output).

Override an auto label by starting a prompt line with a bracket tag:
  12. [char_snake_shed] A humanoid snake stepping out of its own skin...
The tag is stripped before the prompt reaches the sampler.
"""

import csv
import json
import os
import re
import threading

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths

_MANIFEST_LOCK = threading.Lock()

# ---------------------------------------------------------------- word lists
# Edit these freely — they are the whole brain of the labeler.

ANIMALS = [
    "boar", "pig", "hyena", "raccoon", "bear", "kitten", "cat", "snake",
    "magpie", "crane", "mink", "weasel", "mastiff", "dog", "rabbit", "civet",
    "peacock", "tortoise", "turtle", "sparrow", "mole", "fox", "wolf", "goat",
    "horse", "mare", "owl", "crow", "raven", "rat", "mouse", "deer", "moose",
    "badger", "otter", "lion", "tiger", "panda", "monkey", "ape", "frog",
    "toad", "duck", "goose", "swan", "sheep", "ram", "cow", "bull", "donkey",
    "elephant", "camel", "seal", "whale", "bat", "hedgehog", "squirrel",
    "ferret", "stoat", "heron", "stork", "vulture", "hawk", "eagle", "fish",
    "carp", "koi", "dragon", "lizard", "beetle", "spider", "moth",
]

ROLES = [
    "emperor", "empress", "tailor", "thief", "baker", "guard", "singer",
    "reporter", "advisor", "aide", "interpreter", "secretary", "courtier",
    "official", "host", "servant", "musician", "soldier", "officer", "driver",
    "chef", "cook", "judge", "priest", "monk", "teacher", "doctor", "nurse",
    "farmer", "sailor", "clerk", "banker", "mayor", "minister", "king",
    "queen", "prince", "princess", "child", "worker", "attendant", "porter",
    "waiter", "vendor", "merchant", "scribe", "herald", "jester", "butler",
]

GARMENTS = [
    "suit", "apron", "robe", "uniform", "jacket", "gown", "cloak", "coat",
    "dress", "hat", "crown", "tunic", "waistcoat", "armour", "armor",
]

PLACES = [
    "temple", "alley", "square", "boulevard", "avenue", "street", "market",
    "skyline", "corridor", "lobby", "tarmac", "airport", "motorcade", "riser",
    "rooftop", "rooftops", "roofs", "construction", "canal", "station",
    "crossing", "courtyard", "garden", "promenade", "overpass", "hall",
    "overlook", "bedroom", "bakery", "balloon", "parade", "facade",
    "starfield", "earth", "space", "gate", "bridge", "river", "shop", "stall",
    "kitchen", "throne", "chamber", "tomb", "ruin", "mountain", "forest",
    "field", "beach", "desert", "harbour", "harbor", "hotel", "restaurant",
    "theatre", "theater", "stage", "office", "factory", "warehouse", "park",
    "cemetery", "church", "palace", "castle", "tower", "staircase", "stairs",
    "banquet", "pond", "lake", "island", "cave", "tunnel", "bunker", "attic",
    "cellar", "barn", "pier", "dock", "runway", "highway", "road", "lane",
]

QUALIFIERS = [
    "night", "ruined", "ancient", "crowded", "empty", "aerial", "dawn",
    "dusk", "rain", "snow", "foggy", "burning", "flooded", "abandoned",
    "wide", "interior", "exterior", "underground", "derelict",
]

TAG_RE = re.compile(r"^\s*\[([A-Za-z0-9_\-]{2,48})\]\s*")
NUMBERED_RE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+)$")


def _tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def _slug(*parts, max_len=40):
    raw = "_".join(p for p in parts if p)
    raw = re.sub(r"[^a-z0-9_]+", "_", raw.lower())
    raw = re.sub(r"_+", "_", raw).strip("_")
    return raw[:max_len].strip("_") or "untitled"


def _singulars(token):
    """Yield the token and plausible singular forms of it."""
    yield token
    if token.endswith("ies") and len(token) > 4:
        yield token[:-3] + "y"
    if token.endswith("es") and len(token) > 3:
        yield token[:-2]
    if token.endswith("s") and len(token) > 3:
        yield token[:-1]


def _first(tokens, vocabulary):
    for tok in tokens:
        for form in _singulars(tok):
            if form in vocabulary:
                return form
    return None


def guess_label(prompt, mode="auto"):
    """Return (prefix, name, stripped_prompt)."""
    tag_match = TAG_RE.match(prompt or "")
    if tag_match:
        explicit = tag_match.group(1)
        stripped = TAG_RE.sub("", prompt, count=1)
        return "", _slug(explicit), stripped

    text = prompt or ""
    tokens = _tokens(text)
    animal = _first(tokens, set(ANIMALS))
    role = _first(tokens, set(ROLES))
    garment = _first(tokens, set(GARMENTS))
    place = _first(tokens, set(PLACES))
    qualifier = _first(tokens, set(QUALIFIERS))

    if mode == "character":
        is_char = True
    elif mode == "background":
        is_char = False
    else:
        char_score = 0
        char_score += 3 if "humanoid" in tokens else 0
        char_score += 2 if animal else 0
        char_score += 2 if role else 0
        char_score += 1 if garment else 0
        bg_score = 0
        bg_score += 2 if place else 0
        bg_score += 1 if "interior" in tokens or "exterior" in tokens else 0
        bg_score += 1 if "empty" in tokens else 0
        bg_score += 1 if "backdrop" in tokens else 0
        is_char = char_score >= bg_score

    if is_char:
        name = _slug(animal or role or "figure", role if role != animal else None,
                     None if (animal and role) else garment)
        return "char", name, text

    name = _slug(place or qualifier or "plate",
                 qualifier if qualifier and qualifier != place else None)
    return "bg", name, text


def short_description(prompt, words=14):
    text = re.sub(r"\s+", " ", (prompt or "").strip())
    text = TAG_RE.sub("", text)
    parts = text.split(" ")
    out = " ".join(parts[:words])
    return out.rstrip(",;:") + ("..." if len(parts) > words else "")


# ------------------------------------------------------------------- manifest

def _manifest_paths(folder):
    return (
        os.path.join(folder, "manifest.json"),
        os.path.join(folder, "manifest.csv"),
        os.path.join(folder, "manifest.md"),
    )


def _load_index(folder):
    json_path, _, _ = _manifest_paths(folder)
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, list):
                return data
        except (ValueError, OSError):
            pass
    return []


def _write_manifest(folder, entries):
    json_path, csv_path, md_path = _manifest_paths(folder)

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(entries, handle, indent=2, ensure_ascii=False)

    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["label", "file", "number", "description", "prompt", "source"])
        for row in entries:
            writer.writerow([
                row.get("label", ""), row.get("file", ""), row.get("number", ""),
                row.get("description", ""), row.get("prompt", ""),
                row.get("source", ""),
            ])

    characters = [r for r in entries if r.get("label", "").startswith("char")]
    backgrounds = [r for r in entries if r.get("label", "").startswith("bg")]
    other = [r for r in entries if r not in characters and r not in backgrounds]

    lines = ["# Asset manifest", "", f"{len(entries)} images.", ""]
    for heading, rows in (("Characters", characters),
                          ("Backgrounds", backgrounds),
                          ("Other", other)):
        if not rows:
            continue
        lines += [f"## {heading}", "", "| label | file | n | description |",
                  "| --- | --- | --- | --- |"]
        for row in sorted(rows, key=lambda r: r.get("label", "")):
            desc = str(row.get("description", "")).replace("|", "/")
            lines.append(
                f"| `{row.get('label','')}` | {row.get('file','')} | "
                f"{row.get('number','')} | {desc} |"
            )
        lines.append("")

    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


# ---------------------------------------------------------------------- nodes

class PromptFileCyclerNorfmare:
    """Reads a numbered 'n. prompt' file and hands out one line at a time."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "", "multiline": False}),
                "index": ("INT", {"default": 1, "min": 1, "max": 100000,
                                  "control_after_generate": True}),
                "wrap": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("prompt", "number", "total")
    FUNCTION = "read"
    CATEGORY = "Norfmare/prompts"

    @classmethod
    def IS_CHANGED(cls, file_path, index, wrap):
        try:
            return f"{os.path.getmtime(file_path)}-{index}-{wrap}"
        except OSError:
            return f"missing-{index}"

    def read(self, file_path, index, wrap):
        if not file_path or not os.path.isfile(file_path):
            raise FileNotFoundError(f"Prompt file not found: {file_path}")

        entries = []
        with open(file_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                match = NUMBERED_RE.match(line)
                if match:
                    entries.append((int(match.group(1)), match.group(2).strip()))
                else:
                    entries.append((len(entries) + 1, line.strip()))

        if not entries:
            raise ValueError(f"No prompts found in {file_path}")

        position = index - 1
        if position >= len(entries):
            if not wrap:
                raise IndexError(
                    f"index {index} past end ({len(entries)} prompts)"
                )
            position %= len(entries)

        number, prompt = entries[position]
        return (prompt, number, len(entries))


class AutoLabelNorfmare:
    """Turns a prompt into a short filename-safe label."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"forceInput": True}),
                "mode": (["auto", "character", "background"],),
                "prefix_style": (["prefix_underscore", "none"],),
                "description_words": ("INT", {"default": 14, "min": 4, "max": 60}),
            },
            "optional": {
                "extra_prefix": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("label", "description", "prompt")
    FUNCTION = "label"
    CATEGORY = "Norfmare/prompts"

    def label(self, prompt, mode, prefix_style, description_words,
              extra_prefix=""):
        prefix, name, stripped = guess_label(prompt, mode)
        if prefix_style == "none":
            prefix = ""
        label = _slug(extra_prefix, prefix, name, max_len=64)
        return (label, short_description(stripped, description_words), stripped)


class LabeledImageSaverNorfmare:
    """Saves images under their label and maintains the manifest."""

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "label": ("STRING", {"forceInput": True}),
                "folder": ("STRING", {"default": "norfmare_assets"}),
            },
            "optional": {
                "description": ("STRING", {"forceInput": True}),
                "prompt_text": ("STRING", {"forceInput": True}),
                "source_name": ("STRING", {"forceInput": True}),
                "number": ("INT", {"default": 0, "min": 0, "max": 100000}),
                "number_in_filename": ("BOOLEAN", {"default": True}),
                "overwrite": ("BOOLEAN", {"default": False}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "Norfmare/io"

    def save(self, images, label, folder, description="", prompt_text="",
             source_name="", number=0, number_in_filename=True, overwrite=False,
             prompt=None, extra_pnginfo=None):
        target_dir = folder if os.path.isabs(folder) else os.path.join(
            self.output_dir, folder)
        os.makedirs(target_dir, exist_ok=True)

        label = _slug(label, max_len=64)

        results = []
        with _MANIFEST_LOCK:
            entries = _load_index(target_dir)
            taken = {row.get("file", "") for row in entries}

            # Re-filing a source image we have already seen rewrites the file
            # it already has, under the name it was first given, instead of
            # allocating label_02, label_03... Without this, looping a folder
            # (wrap on, queue count above the image count) buries the output in
            # copies of the same few pictures — and a model that words its
            # answer differently each run scatters them under different names.
            previous = ""
            if source_name:
                for row in entries:
                    if row.get("source") == source_name:
                        previous = row.get("file", "")
                        label = row.get("label", "") or label
                        break

            stem = (f"{number:03d}_{label}"
                    if (number and number_in_filename) else label)

            for offset, image in enumerate(images):
                array = 255.0 * image.cpu().numpy()
                pil_image = Image.fromarray(
                    np.clip(array, 0, 255).astype(np.uint8))

                candidate = stem if len(images) == 1 else f"{stem}_{offset + 1:02d}"
                filename = f"{candidate}.png"
                if previous and len(images) == 1:
                    filename = previous
                elif not overwrite:
                    counter = 2
                    while (filename in taken
                           or os.path.exists(os.path.join(target_dir, filename))):
                        filename = f"{candidate}_{counter:02d}.png"
                        counter += 1

                metadata = PngInfo()
                metadata.add_text("norfmare_label", label)
                if prompt_text:
                    metadata.add_text("norfmare_prompt", prompt_text)
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                if extra_pnginfo is not None:
                    for key, value in extra_pnginfo.items():
                        metadata.add_text(key, json.dumps(value))

                pil_image.save(os.path.join(target_dir, filename),
                               pnginfo=metadata, compress_level=4)
                taken.add(filename)

                entries = [
                    row for row in entries
                    if row.get("file") != filename
                    and not (source_name and row.get("source") == source_name)
                ]
                entries.append({
                    "label": label,
                    "file": filename,
                    "number": number or "",
                    "description": description or short_description(prompt_text),
                    "prompt": prompt_text or "",
                    "source": source_name or "",
                })
                results.append({
                    "filename": filename,
                    "subfolder": "" if os.path.isabs(folder) else folder,
                    "type": "output",
                })

            _write_manifest(target_dir, entries)

        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {
    "PromptFileCyclerNorfmare": PromptFileCyclerNorfmare,
    "AutoLabelNorfmare": AutoLabelNorfmare,
    "LabeledImageSaverNorfmare": LabeledImageSaverNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptFileCyclerNorfmare": "Prompt File Cycler (Norfmare)",
    "AutoLabelNorfmare": "Auto Label (Norfmare)",
    "LabeledImageSaverNorfmare": "Labeled Image Saver (Norfmare)",
}
