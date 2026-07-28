"""
norfmare_project_paths.py  -- module of the norfmare_nodes pack.

Project Paths Norfmare: one folder in, every derived path out.

Set project_root once. The node builds the characters, backgrounds, audio,
output and gate-state folders from it, and optionally reads the prompt list
from a text file in the project. Then you never retype a path again -- switch
projects by changing this one field.

WHY IT ALSO MAKES THINGS SAFER
  state_dir feeds BOTH VideoGateNorfmare.rejects_dir AND
  ClipSelectorNorfmare.state_dir from a single output. Those two MUST match or
  the selector reads a different folder than the gate writes and silently
  skips clips. Driving both from here makes that mismatch impossible.

WIRING
  characters_dir  -> CharacterRouterNorfmare.characters_folder
  backgrounds_dir -> CharacterRouterNorfmare.backgrounds_folder
  audio_dir       -> FolderAudioLoader.folder_path
  output_dir      -> NumberedVideoSaverNorfmare.output_folder
  state_dir       -> VideoGateNorfmare.rejects_dir  AND  ClipSelectorNorfmare.state_dir
  prompts         -> ClipSelectorNorfmare.prompts   (only if you keep the list in a file)

NOTES
  - Subfolder names default to the current project layout; change them only if
    your folders are arranged differently.
  - Paths are normalised to the OS separator, so mixing "/" and "\\" in the
    subdir fields is fine.
  - The node does NOT create the characters/backgrounds/audio folders (they
    must already hold your assets); a wrong root should surface as "folder not
    found" downstream rather than be masked by an empty folder. It warns if
    project_root itself does not exist.
  - prompts is read only if prompts_file exists; otherwise it is empty and you
    paste the list into the selector as before.

Register in __init__.py (or rely on auto-discovery if the pack uses it):
    from .norfmare_project_paths import (
        NODE_CLASS_MAPPINGS as _PP_CLASSES,
        NODE_DISPLAY_NAME_MAPPINGS as _PP_NAMES,
    )
    NODE_CLASS_MAPPINGS.update(_PP_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_PP_NAMES)
"""

import os
import re


def _clean(s):
    return (s or "").strip().strip('"').strip("'")


class ProjectPathsNorfmare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project_root": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": r"C:\...\ProjectName\Bilder",
                    "tooltip": "The one folder everything else lives under. Set this and forget the rest.",
                }),
                "characters_subdir": ("STRING", {"default": "characters"}),
                "backgrounds_subdir": ("STRING", {"default": "backgrounds"}),
                "audio_subdir": ("STRING", {"default": "aud/ch"}),
                "output_subdir": ("STRING", {"default": "vid"}),
                "state_subdir": ("STRING", {
                    "default": "vid/r",
                    "tooltip": "Gate state + reports. Feeds both the gate and the selector.",
                }),
                "prompts_file": ("STRING", {
                    "default": "prompts.txt",
                    "tooltip": "Relative to project_root. Read if it exists; otherwise prompts output is empty and you paste into the selector.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("characters_dir", "backgrounds_dir", "audio_dir",
                    "output_dir", "state_dir", "prompts")
    FUNCTION = "build"
    CATEGORY = "Norfmare/util"

    @classmethod
    def IS_CHANGED(cls, project_root, characters_subdir, backgrounds_subdir,
                   audio_subdir, output_subdir, state_subdir, prompts_file):
        # Re-run every time so an edited prompts file on disk is picked up.
        # Outputs are deterministic strings, so unchanged values still let
        # downstream nodes use their cache.
        return float("NaN")

    def _join(self, root, sub):
        parts = [p for p in re.split(r"[\\/]+", _clean(sub)) if p]
        return os.path.normpath(os.path.join(root, *parts)) if parts else os.path.normpath(root)

    def build(self, project_root, characters_subdir, backgrounds_subdir,
              audio_subdir, output_subdir, state_subdir, prompts_file):
        root = _clean(project_root)
        if not root:
            raise ValueError("ProjectPathsNorfmare: project_root is empty.")

        characters_dir = self._join(root, characters_subdir)
        backgrounds_dir = self._join(root, backgrounds_subdir)
        audio_dir = self._join(root, audio_subdir)
        output_dir = self._join(root, output_subdir)
        state_dir = self._join(root, state_subdir)

        if not os.path.isdir(root):
            print(f"[ProjectPaths] WARNING: project_root does not exist: {root}")

        prompts = ""
        pf = _clean(prompts_file)
        if pf:
            ppath = self._join(root, pf)
            if os.path.isfile(ppath):
                try:
                    with open(ppath, "r", encoding="utf-8") as f:
                        prompts = f.read()
                    n = prompts.count("\n") + 1 if prompts else 0
                    print(f"[ProjectPaths] loaded prompts from {ppath} ({n} lines)")
                except Exception as e:
                    print(f"[ProjectPaths] could not read prompts file {ppath}: {e}")
            else:
                print(f"[ProjectPaths] no prompts file at {ppath} "
                      f"(prompts output empty -- paste into the selector instead)")

        print(f"[ProjectPaths] root={root}")
        return (characters_dir, backgrounds_dir, audio_dir, output_dir,
                state_dir, prompts)


NODE_CLASS_MAPPINGS = {"ProjectPathsNorfmare": ProjectPathsNorfmare}
NODE_DISPLAY_NAME_MAPPINGS = {"ProjectPathsNorfmare": "Project Paths (Norfmare)"}
