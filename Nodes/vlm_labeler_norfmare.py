"""
vlm_labeler_norfmare.py — drop into norfmare_nodes/ alongside
auto_labeler_norfmare.py (it imports the naming and manifest helpers from it).

Two nodes:

  VLMLabelImageNorfmare   IMAGE in -> label + description out, from what the
                          model actually sees. Drop-in replacement for
                          AutoLabelNorfmare when the prompt text is a poor
                          guide to the picture.

  VLMLabelFolderNorfmare  points at a folder of already-generated images,
                          captions every one, renames or copies them to
                          bg_*/char_* names and writes manifest.md/.csv/.json.
                          Run it once over everything you have sitting
                          unlabelled.

Model: Moondream2 via transformers. Set model_path to a local snapshot
directory or leave the Hugging Face repo id to let transformers resolve it
from your usual cache.
"""

import os
import re
import shutil

import numpy as np
import torch
from PIL import Image

try:
    from .auto_labeler_norfmare import (
        _load_index, _slug, _write_manifest, guess_label, short_description,
    )
except ImportError:  # loaded as a flat module
    from auto_labeler_norfmare import (
        _load_index, _slug, _write_manifest, guess_label, short_description,
    )

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

DEFAULT_CAPTION_QUESTION = "Describe this image in one short sentence."

SUBJECT_QUESTION = (
    "In three words or fewer, name the main subject of this image."
)
CHARACTER_QUESTION = (
    "In three words or fewer, name the main character or creature in this "
    "image, including what makes them distinctive — for example 'saxophone "
    "player' or 'bear baker'. Answer with the name only."
)
PLACE_QUESTION = (
    "In three words or fewer, name the place or setting shown in this image, "
    "for example 'temple courtyard' or 'rainy alley'. Answer with the place "
    "only."
)
DETAIL_QUESTION = (
    "In two words or fewer, what is the main subject wearing, holding or "
    "doing that makes this image distinctive? Answer with the detail only."
)

# Answers so generic that they file every picture under the same name. When we
# get one of these back we ask a follow-up question rather than accept it.
GENERIC_NAMES = {
    "man", "woman", "boy", "girl", "person", "people", "figure", "figurine",
    "character", "child", "adult", "male", "female", "human", "guy", "lady",
    "doll", "toy", "model", "statue", "sculpture", "portrait", "someone",
    "room", "interior", "exterior", "place", "setting", "background",
    "landscape", "environment", "area", "space", "plate",
}
KIND_QUESTION = (
    "Answer with one word only. Is this image a portrait of a single "
    "character, or an environment with no main character? "
    "Answer 'character' or 'environment'."
)

# Words that carry no filing information — stripped before a model answer
# becomes a filename.
NAME_STOPWORDS = {
    "a", "an", "the", "this", "that", "there", "it", "its", "his", "her",
    "their", "of", "in", "on", "at", "to", "with", "and", "or", "is", "are",
    "was", "were", "be", "shows", "showing", "depicts", "depicting",
    "featuring", "image", "picture", "photo", "photograph", "illustration",
    "drawing", "painting", "render", "rendering", "artwork", "shot", "view",
    "close", "up", "closeup", "main", "subject", "answer", "name", "called",
    "appears", "seems", "looks", "like", "some", "kind", "sort", "type",
    "playing", "plays", "holding", "holds", "wearing", "wears", "standing",
    "stands", "sitting", "sits", "doing", "does", "front", "made",
}

_MODEL_CACHE = {}


# ------------------------------------------------------------------ moondream

def _resolve_device(choice):
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_moondream(model_path, revision, device):
    """Load and cache Moondream2. Returns (model, tokenizer_or_None)."""
    key = (model_path, revision, device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"trust_remote_code": True}
    if revision.strip():
        kwargs["revision"] = revision.strip()
    if device == "cuda":
        kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model = model.to(device)
    model.eval()

    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, **(
            {"revision": revision.strip()} if revision.strip() else {}))
    except Exception:
        pass

    _MODEL_CACHE[key] = (model, tokenizer)
    return model, tokenizer


def _text(value, key):
    """Normalise whatever a Moondream revision hands back into a string."""
    if isinstance(value, dict):
        value = value.get(key, "")
    if isinstance(value, (list, tuple)):
        value = " ".join(str(part) for part in value)
    elif hasattr(value, "__next__"):  # streaming generator
        value = "".join(str(part) for part in value)
    return str(value).strip()


def _ask(model, tokenizer, pil_image, question, allow_caption_fallback=False):
    """Ask a question. Moondream's API moved around between revisions.

    `caption()` ignores the question entirely, so it is only an acceptable
    fallback when the caller actually wants a caption. Using it to answer a
    question silently returns a generic description as if it were the answer,
    which is how every image ended up filed as bg_plate.
    """
    errors = []
    if hasattr(model, "query"):
        try:
            return _text(model.query(pil_image, question), "answer")
        except Exception as error:
            errors.append(f"query: {error}")
    if hasattr(model, "answer_question") and hasattr(model, "encode_image"):
        try:
            encoded = model.encode_image(pil_image)
            return _text(
                model.answer_question(encoded, question, tokenizer), "answer")
        except Exception as error:
            errors.append(f"answer_question: {error}")
    if allow_caption_fallback and hasattr(model, "caption"):
        try:
            return _text(model.caption(pil_image, length="short"), "caption")
        except Exception as error:
            errors.append(f"caption: {error}")

    if not any(hasattr(model, name)
               for name in ("query", "answer_question", "caption")):
        raise RuntimeError(
            "Could not call this model — no query/answer_question/caption "
            "method. Check that trust_remote_code loaded the Moondream code "
            "properly."
        )
    # The model works but cannot answer questions on this revision; the caller
    # falls back to naming from the caption.
    if errors:
        print("[VLMLabel] question failed (" + "; ".join(errors) + ")")
    return ""


def _caption(model, tokenizer, pil_image, caption_question):
    """Caption the image, honouring a custom question if one was given."""
    asked = (caption_question or "").strip()
    if asked and asked != DEFAULT_CAPTION_QUESTION:
        answer = _ask(model, tokenizer, pil_image, asked)
        if answer:
            return answer

    if hasattr(model, "caption"):
        try:
            text = _text(model.caption(pil_image, length="short"), "caption")
            if text:
                return text
        except Exception:
            pass
    return _ask(model, tokenizer, pil_image,
                asked or DEFAULT_CAPTION_QUESTION,
                allow_caption_fallback=True)


def _name_from_text(text, max_words=3):
    """Turn a model answer into filename words, keeping what it actually said."""
    words = [word for word in re.findall(r"[a-z0-9]+", (text or "").lower())
             if word not in NAME_STOPWORDS and len(word) > 1]
    return "_".join(words[:max_words])


def _strip_words(text, used):
    """Drop words already in the name so the detail adds something new."""
    spent = set(used) | GENERIC_NAMES
    return " ".join(word for word in re.findall(r"[a-z0-9]+", (text or "").lower())
                    if word not in spent)


def describe_and_label(model, tokenizer, pil_image, caption_question,
                       mode="auto", extra_prefix=""):
    """Return (label, caption)."""
    caption = _caption(model, tokenizer, pil_image, caption_question)

    kind = mode
    if mode == "auto":
        answer = _ask(model, tokenizer, pil_image, KIND_QUESTION).lower()
        if "character" in answer or "portrait" in answer or "person" in answer:
            kind = "character"
        elif ("environment" in answer or "landscape" in answer
                or "scene" in answer or "setting" in answer):
            kind = "background"
        else:
            kind = "auto"

    # Ask for the thing we are actually filing it under, so a background gets
    # named after its setting rather than after whoever is standing in it.
    if kind == "background":
        question = PLACE_QUESTION
    elif kind == "character":
        question = CHARACTER_QUESTION
    else:
        question = SUBJECT_QUESTION
    subject = _ask(model, tokenizer, pil_image, question)

    # The word lists only decide char_ vs bg_ — the name itself comes from
    # what the model said. Falling back to the vocabulary for the name is what
    # collapsed everything to bg_plate whenever the setting was not one of the
    # ~80 hardcoded place words.
    prefix, vocabulary_name, _ = guess_label(f"{subject}. {caption}", kind)
    name = (_name_from_text(subject)
            or _name_from_text(caption)
            or vocabulary_name)

    # "man", "woman", "room" file every picture under one name. Ask what makes
    # this one different rather than letting the saver append _02, _03, ...
    if name and all(part in GENERIC_NAMES for part in name.split("_")):
        detail = _name_from_text(
            _ask(model, tokenizer, pil_image, DETAIL_QUESTION), max_words=2)
        if not detail:
            detail = _name_from_text(
                _strip_words(caption, name.split("_")), max_words=2)
        if detail:
            name = f"{name}_{detail}"

    label = _slug(extra_prefix, prefix, name, max_len=64)
    return label, caption


def _tensor_to_pil(image_tensor):
    array = 255.0 * image_tensor.cpu().numpy()
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------- nodes

class VLMLabelImageNorfmare:
    """Label an image in-graph from what the model sees."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "model_path": ("STRING", {"default": "vikhyatk/moondream2"}),
                "revision": ("STRING", {"default": ""}),
                "device": (["auto", "cuda", "cpu"],),
                "mode": (["auto", "character", "background"],),
                "caption_question": ("STRING", {
                    "default": "Describe this image in one short sentence.",
                    "multiline": True}),
            },
            "optional": {
                "extra_prefix": ("STRING", {"default": ""}),
                "unload_after": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("label", "description")
    FUNCTION = "run"
    CATEGORY = "Norfmare/vlm"

    def run(self, images, model_path, revision, device, mode,
            caption_question, extra_prefix="", unload_after=False):
        resolved = _resolve_device(device)
        model, tokenizer = load_moondream(model_path, revision, resolved)

        label, caption = describe_and_label(
            model, tokenizer, _tensor_to_pil(images[0]),
            caption_question, mode, extra_prefix)

        if unload_after:
            _MODEL_CACHE.clear()
            if resolved == "cuda":
                torch.cuda.empty_cache()

        return (label, caption)


class VLMLabelFolderNorfmare:
    """Caption a whole folder of existing images and write the manifest."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_folder": ("STRING", {"default": ""}),
                "action": (["copy to output folder", "rename in place",
                            "manifest only"],),
                "output_folder": ("STRING", {"default": ""}),
                "model_path": ("STRING", {"default": "vikhyatk/moondream2"}),
                "revision": ("STRING", {"default": ""}),
                "device": (["auto", "cuda", "cpu"],),
                "mode": (["auto", "character", "background"],),
                "caption_question": ("STRING", {
                    "default": "Describe this image in one short sentence.",
                    "multiline": True}),
            },
            "optional": {
                "extra_prefix": ("STRING", {"default": ""}),
                "max_images": ("INT", {"default": 0, "min": 0, "max": 100000}),
                "skip_already_labeled": ("BOOLEAN", {"default": True}),
                "unload_after": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("report", "count")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Norfmare/vlm"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # always re-run when queued

    def run(self, source_folder, action, output_folder, model_path, revision,
            device, mode, caption_question, extra_prefix="", max_images=0,
            skip_already_labeled=True, unload_after=True):
        if not source_folder or not os.path.isdir(source_folder):
            raise NotADirectoryError(f"Source folder not found: {source_folder}")

        target_dir = output_folder.strip() or source_folder
        if action == "copy to output folder":
            if not output_folder.strip():
                raise ValueError("Set an output_folder for copy mode.")
            os.makedirs(target_dir, exist_ok=True)
        elif action == "rename in place":
            target_dir = source_folder

        files = sorted(
            entry for entry in os.listdir(source_folder)
            if entry.lower().endswith(IMAGE_EXTENSIONS)
            and os.path.isfile(os.path.join(source_folder, entry))
        )
        if skip_already_labeled:
            files = [f for f in files
                     if not re.match(r"^(\d+_)?(bg|char)_", f, flags=re.I)]
        if max_images:
            files = files[:max_images]

        if not files:
            return ("Nothing to do — no unlabelled images found.", 0)

        resolved = _resolve_device(device)
        model, tokenizer = load_moondream(model_path, revision, resolved)

        entries = _load_index(target_dir)
        taken = {row.get("file", "") for row in entries}
        taken.update(os.listdir(target_dir))
        # source file -> the name we already gave it, so a second pass over the
        # same folder rewrites rather than piling up label_02, label_03...
        by_source = {row["source"]: row.get("file", "")
                     for row in entries if row.get("source")}

        lines = []
        processed = 0
        for filename in files:
            source_path = os.path.join(source_folder, filename)
            try:
                with Image.open(source_path) as handle:
                    pil_image = handle.convert("RGB")
            except OSError as error:
                lines.append(f"skipped {filename}: {error}")
                continue

            try:
                label, caption = describe_and_label(
                    model, tokenizer, pil_image, caption_question, mode,
                    extra_prefix)
            except Exception as error:
                lines.append(f"skipped {filename}: {error}")
                continue

            extension = os.path.splitext(filename)[1].lower()
            new_name = by_source.get(filename, "")
            if not new_name:
                new_name = f"{label}{extension}"
                counter = 2
                while new_name in taken:
                    new_name = f"{label}_{counter:02d}{extension}"
                    counter += 1
            taken.add(new_name)

            destination = os.path.join(target_dir, new_name)
            if action == "copy to output folder":
                shutil.copy2(source_path, destination)
            elif action == "rename in place":
                os.rename(source_path, destination)
            else:
                new_name = filename  # manifest only: leave the file alone

            entries = [row for row in entries
                       if row.get("file") != new_name
                       and row.get("source") != filename]
            entries.append({
                "label": label,
                "file": new_name,
                "number": "",
                "description": short_description(caption, 20),
                "prompt": caption,
                "source": filename,
            })
            by_source[filename] = new_name
            lines.append(f"{filename} -> {new_name}")
            processed += 1

        _write_manifest(target_dir, entries)

        if unload_after:
            _MODEL_CACHE.clear()
            if resolved == "cuda":
                torch.cuda.empty_cache()

        report = (f"{processed} image(s) labelled into {target_dir}\n"
                  + "\n".join(lines))
        return (report, processed)


NODE_CLASS_MAPPINGS = {
    "VLMLabelImageNorfmare": VLMLabelImageNorfmare,
    "VLMLabelFolderNorfmare": VLMLabelFolderNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VLMLabelImageNorfmare": "VLM Label Image (Norfmare)",
    "VLMLabelFolderNorfmare": "VLM Label Folder (Norfmare)",
}
