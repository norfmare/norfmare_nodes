"""
image_saver_matched_name_norfmare.py

MatchedNameImageSaverNorfmare
    Save images into a SEPARATE folder under the SAME filename as the image
    that was loaded. Built for batch art-style conversion: point the loader at
    the old-style folder, run the restyle, land the results in the new-style
    folder with identical names so the two folders stay 1:1.

Drop into:
    ComfyUI/custom_nodes/norfmare_nodes/
The pack's auto-discovery __init__.py picks it up.

Two ways to get the name (name_source widget):

  from_input_name    (preferred, no desync possible)
      Wire the loader's filename/path output into `filename`. Accepts a bare
      name, a full path, or a newline- (or comma-) separated list matching the
      image batch. Basename is taken, extension is dropped, stem is reused.

  from_folder_index  (fallback, use only if the loader emits no name)
      Re-lists `source_folder` and takes name[index] (+batch). This is the
      exact failure class that desynced the audio pairing: it only holds while
      the saver's listing rule matches the loader's. Out-of-range raises, never
      clamps. sort_mode must match whatever the loader does.

No fallback folders anywhere: a blank output_folder is a hard pre-save error.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

try:
    import folder_paths  # ComfyUI
except Exception:  # pragma: no cover
    folder_paths = None


_TAG = "[MatchedNameImageSaver]"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
SAVEABLE_EXTS = IMAGE_EXTS  # what "same_as_input" is allowed to pass through


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _clean_path(p) -> str:
    """Strip only MATCHED wrapping quote pairs - never a bare trailing quote.

    Same rule as the router fix: episode folder names contain apostrophes, and
    a naive strip("'") eats the trailing one and silently breaks the path.
    """
    if p is None:
        return ""
    s = str(p).strip()
    for q in ('"', "'"):
        if len(s) >= 2 and s[0] == q and s[-1] == q:
            s = s[1:-1].strip()
            break
    return os.path.expandvars(os.path.expanduser(s))


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _list_images(folder: str, sort_mode: str):
    if not os.path.isdir(folder):
        raise RuntimeError(f"{_TAG} source_folder is not a folder: {folder}")
    entries = [
        e for e in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, e))
        and e.lower().endswith(IMAGE_EXTS)
    ]
    if sort_mode == "natural":
        entries.sort(key=_natural_key)
    else:
        entries.sort()
    if not entries:
        raise RuntimeError(f"{_TAG} no image files found in source_folder: {folder}")
    return entries


def _split_names(raw: str):
    """Loader outputs vary: one name, newline-joined list, or comma-joined."""
    if raw is None:
        return []
    raw = str(raw).strip()
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"[\r\n]+", raw)]
    parts = [p for p in parts if p]
    if len(parts) == 1 and "," in parts[0]:
        comma = [p.strip() for p in parts[0].split(",")]
        comma = [p for p in comma if p]
        if len(comma) > 1:
            parts = comma
    return [_clean_path(p) for p in parts]


def _stem_and_ext(name: str):
    base = os.path.basename(name.replace("\\", "/").rstrip("/"))
    stem, ext = os.path.splitext(base)
    return stem, ext.lower()


def _sanitize_stem(stem: str) -> str:
    stem = stem.strip().strip(".")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem)
    return stem or "image"


_ICC_CACHE = {"done": False, "data": None}


def _srgb_icc():
    """Same colorspace handling as the numbered savers: tag output sRGB."""
    if _ICC_CACHE["done"]:
        return _ICC_CACHE["data"]
    data = None
    try:
        from PIL import ImageCms
        data = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    except Exception as exc:  # pragma: no cover
        print(f"{_TAG} WARNING could not build sRGB ICC profile ({exc}) - saving untagged")
    _ICC_CACHE["done"] = True
    _ICC_CACHE["data"] = data
    return data


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t.detach().cpu().float().numpy()
    if arr.ndim == 2:
        arr = arr[..., None]
    arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ch = arr.shape[-1]
    if ch == 1:
        return Image.fromarray(arr[..., 0], mode="L").convert("RGB")
    if ch == 3:
        return Image.fromarray(arr, mode="RGB")
    if ch == 4:
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr[..., :3], mode="RGB")


def _unique_path(path: str) -> str:
    root, ext = os.path.splitext(path)
    n = 1
    while os.path.exists(path):
        path = f"{root}_{n:03d}{ext}"
        n += 1
        if n > 9999:
            raise RuntimeError(f"{_TAG} could not find a free filename for {root}{ext}")
    return path


# ----------------------------------------------------------------------------
# node
# ----------------------------------------------------------------------------

class MatchedNameImageSaverNorfmare:
    """Save an image batch under the input images' own filenames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "output_folder": ("STRING", {"default": "", "multiline": False}),
                "name_source": (["from_input_name", "from_folder_index"],),
                "extension": (["same_as_input", "png", "jpg", "webp"],),
                "if_exists": (["overwrite", "skip", "error", "increment"],),
            },
            "optional": {
                "filename": ("STRING", {"default": "", "multiline": False}),
                "source_folder": ("STRING", {"default": "", "multiline": False}),
                "index": ("INT", {"default": 0, "min": 0, "max": 1_000_000}),
                "sort_mode": (["lexicographic", "natural"],),
                "stem_prefix": ("STRING", {"default": "", "multiline": False}),
                "stem_suffix": ("STRING", {"default": "", "multiline": False}),
                "quality": ("INT", {"default": 95, "min": 1, "max": 100}),
                "png_compression": ("INT", {"default": 4, "min": 0, "max": 9}),
                "embed_workflow": ("BOOLEAN", {"default": False}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("paths", "saved_count")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "Norfmare/image"

    # ------------------------------------------------------------------
    def _resolve_stems(self, batch, name_source, filename, source_folder,
                       index, sort_mode):
        if name_source == "from_input_name":
            names = _split_names(filename)
            if not names:
                raise RuntimeError(
                    f"{_TAG} name_source=from_input_name but `filename` is empty. "
                    "Wire the loader's filename/path output into this node, or "
                    "switch name_source to from_folder_index."
                )
            if len(names) != batch:
                if len(names) == 1 and batch > 1:
                    raise RuntimeError(
                        f"{_TAG} got 1 filename for a batch of {batch}. Run the "
                        "folder one image at a time, or feed a newline-separated "
                        "name list matching the batch - refusing to invent names."
                    )
                raise RuntimeError(
                    f"{_TAG} filename count ({len(names)}) != image batch ({batch}). "
                    "Refusing to save under mismatched names."
                )
            return [_stem_and_ext(n) for n in names], None

        src = _clean_path(source_folder)
        if not src:
            raise RuntimeError(
                f"{_TAG} name_source=from_folder_index but `source_folder` is blank."
            )
        entries = _list_images(src, sort_mode)
        end = int(index) + batch
        if int(index) < 0 or end > len(entries):
            raise RuntimeError(
                f"{_TAG} index {index} + batch {batch} = {end} exceeds "
                f"{len(entries)} images in {src}. Not clamping - fix the index or "
                "the folder so the count matches."
            )
        picked = entries[int(index):end]
        return [_stem_and_ext(p) for p in picked], src

    # ------------------------------------------------------------------
    def save(self, images, output_folder, name_source, extension, if_exists,
             filename="", source_folder="", index=0, sort_mode="lexicographic",
             stem_prefix="", stem_suffix="", quality=95, png_compression=4,
             embed_workflow=False, prompt=None, extra_pnginfo=None):

        out_dir = _clean_path(output_folder)
        if not out_dir:
            raise RuntimeError(
                f"{_TAG} output_folder is blank. Paste the new-style folder path - "
                "this node never falls back to the ComfyUI output directory."
            )

        if isinstance(images, (list, tuple)):
            images = torch.cat([i if i.ndim == 4 else i.unsqueeze(0) for i in images], dim=0)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        batch = int(images.shape[0])
        if batch == 0:
            raise RuntimeError(f"{_TAG} received an empty image batch.")

        pairs, src_used = self._resolve_stems(
            batch, name_source, filename, source_folder, index, sort_mode
        )

        os.makedirs(out_dir, exist_ok=True)
        if src_used and os.path.normcase(os.path.normpath(src_used)) == \
                os.path.normcase(os.path.normpath(out_dir)):
            raise RuntimeError(
                f"{_TAG} source_folder and output_folder are the same path - that "
                "would overwrite your originals. Point output_folder somewhere else."
            )

        icc = _srgb_icc()
        saved_paths = []
        skipped = 0

        for i in range(batch):
            stem, in_ext = pairs[i]
            stem = _sanitize_stem(f"{stem_prefix}{stem}{stem_suffix}")

            if extension == "same_as_input":
                ext = in_ext if in_ext in SAVEABLE_EXTS else ".png"
                if not in_ext:
                    print(f"{_TAG} '{pairs[i][0]}' had no extension - saving .png")
            else:
                ext = "." + extension

            path = os.path.join(out_dir, stem + ext)

            if os.path.exists(path):
                if if_exists == "skip":
                    print(f"{_TAG} exists, skipping: {path}")
                    skipped += 1
                    continue
                if if_exists == "error":
                    raise RuntimeError(f"{_TAG} file already exists: {path}")
                if if_exists == "increment":
                    path = _unique_path(path)

            img = _tensor_to_pil(images[i])
            fmt_ext = os.path.splitext(path)[1].lower()

            kwargs = {}
            if icc:
                kwargs["icc_profile"] = icc

            if fmt_ext == ".png":
                kwargs["compress_level"] = int(png_compression)
                if embed_workflow:
                    meta = PngInfo()
                    try:
                        if prompt is not None:
                            meta.add_text("prompt", json.dumps(prompt))
                        if extra_pnginfo:
                            for k, v in extra_pnginfo.items():
                                meta.add_text(k, json.dumps(v))
                        kwargs["pnginfo"] = meta
                    except Exception as exc:
                        print(f"{_TAG} WARNING could not embed workflow metadata: {exc}")
            elif fmt_ext in (".jpg", ".jpeg"):
                if img.mode == "RGBA":
                    img = img.convert("RGB")
                kwargs["quality"] = int(quality)
                kwargs["subsampling"] = 0
                kwargs["optimize"] = True
            elif fmt_ext == ".webp":
                kwargs["quality"] = int(quality)
                if int(quality) >= 100:
                    kwargs["lossless"] = True
            elif fmt_ext in (".tif", ".tiff", ".bmp"):
                if fmt_ext == ".bmp" and img.mode == "RGBA":
                    img = img.convert("RGB")

            img.save(path, **kwargs)
            saved_paths.append(path)
            print(f"{_TAG} {pairs[i][0]}{in_ext or ''}  ->  {path}")

        print(f"{_TAG} saved {len(saved_paths)} / {batch}"
              + (f" ({skipped} skipped, already existed)" if skipped else ""))

        result = {"result": ("\n".join(saved_paths), len(saved_paths))}

        # Preview only works for files under the ComfyUI output dir; skip silently
        # for arbitrary folders so no phantom previews appear.
        try:
            if folder_paths is not None and saved_paths:
                out_root = os.path.normpath(folder_paths.get_output_directory())
                previews = []
                for p in saved_paths:
                    np_ = os.path.normpath(p)
                    if os.path.normcase(np_).startswith(os.path.normcase(out_root + os.sep)):
                        rel = os.path.relpath(np_, out_root)
                        previews.append({
                            "filename": os.path.basename(rel),
                            "subfolder": os.path.dirname(rel).replace("\\", "/"),
                            "type": "output",
                        })
                if previews:
                    result["ui"] = {"images": previews}
        except Exception:
            pass

        return result


NODE_CLASS_MAPPINGS = {
    "MatchedNameImageSaverNorfmare": MatchedNameImageSaverNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MatchedNameImageSaverNorfmare": "Save Images (Matched Name) [Norfmare]",
}
