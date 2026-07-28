"""
image_folder_loader_norfmare.py — drop into norfmare_nodes/.

  ImageFolderLoaderNorfmare   hands out one image from a folder per run,
                              by index. Set the index control to 'increment'
                              and queue N times to walk the whole folder.

Outputs the filename and stem as strings so downstream nodes can keep the
original name around, and the position as an INT so it can drive the number
prefix on the saver.
"""

import os

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
LABELLED = ("bg_", "char_")


def _already_labelled(filename):
    stem = filename.lower()
    parts = stem.split("_", 1)
    if parts[0].isdigit() and len(parts) > 1:
        stem = parts[1]
    return stem.startswith(LABELLED)


def list_images(folder, sort_by="name", skip_already_labeled=False):
    if not folder or not os.path.isdir(folder):
        raise NotADirectoryError(f"Folder not found: {folder}")

    names = [entry for entry in os.listdir(folder)
             if entry.lower().endswith(IMAGE_EXTENSIONS)
             and os.path.isfile(os.path.join(folder, entry))]

    if skip_already_labeled:
        names = [n for n in names if not _already_labelled(n)]

    if sort_by == "modified":
        names.sort(key=lambda n: os.path.getmtime(os.path.join(folder, n)))
    else:
        names.sort()
    return names


class ImageFolderLoaderNorfmare:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"default": "", "multiline": False}),
                "index": ("INT", {"default": 1, "min": 1, "max": 100000,
                                  "control_after_generate": True}),
                "wrap": ("BOOLEAN", {"default": True}),
                "sort_by": (["name", "modified"],),
                "skip_already_labeled": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("image", "mask", "filename", "stem", "number", "total")
    FUNCTION = "load"
    CATEGORY = "Norfmare/io"

    @classmethod
    def IS_CHANGED(cls, folder, index, wrap, sort_by, skip_already_labeled):
        try:
            return f"{os.path.getmtime(folder)}-{index}-{skip_already_labeled}"
        except OSError:
            return f"missing-{index}"

    def load(self, folder, index, wrap, sort_by, skip_already_labeled):
        names = list_images(folder, sort_by, skip_already_labeled)
        if not names:
            raise ValueError(f"No matching images in {folder}")

        position = index - 1
        if position >= len(names):
            if not wrap:
                raise IndexError(
                    f"Finished — this folder has {len(names)} unlabelled "
                    f"image(s) and the index is now {index}. Nothing went "
                    f"wrong; stop queueing, or set the index back to 1. "
                    f"(Turn 'wrap' on to keep cycling instead.)")
            position %= len(names)

        filename = names[position]
        path = os.path.join(folder, filename)

        with Image.open(path) as handle:
            handle = ImageOps.exif_transpose(handle)
            rgb = handle.convert("RGB")
            array = np.array(rgb).astype(np.float32) / 255.0
            image = torch.from_numpy(array)[None, ]

            if "A" in handle.getbands():
                alpha = np.array(handle.getchannel("A")).astype(np.float32) / 255.0
                mask = 1.0 - torch.from_numpy(alpha)
            else:
                mask = torch.zeros(
                    (rgb.height, rgb.width), dtype=torch.float32)

        stem = os.path.splitext(filename)[0]
        return (image, mask[None, ], filename, stem, position + 1, len(names))


NODE_CLASS_MAPPINGS = {
    "ImageFolderLoaderNorfmare": ImageFolderLoaderNorfmare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageFolderLoaderNorfmare": "Image Folder Loader (Norfmare)",
}
