"""Norfmare Nodes for ComfyUI.

Auto-discovery loader: imports every module in the Nodes/ folder and merges
its node mappings, so dropping a new .py file in Nodes/ is all it takes to
register new nodes — no edits to this file required.

Supports two mapping-name conventions used across the pack:
  * standard:  NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS
  * humming:   NORFMARE_HUMMING_NODE_CLASS_MAPPINGS / ..._DISPLAY_NAME_MAPPINGS
A module that defines neither (helpers, *_core partners imported by their
siblings, etc.) is imported harmlessly and contributes nothing.
"""

import importlib
import pkgutil
import traceback

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# (class-attr, name-attr) pairs to look for on each module, in priority order.
_MAPPING_ATTRS = [
    ("NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"),
    ("NORFMARE_HUMMING_NODE_CLASS_MAPPINGS", "NORFMARE_HUMMING_NODE_DISPLAY_NAME_MAPPINGS"),
]

# Files in Nodes/ that should never be imported as node modules.
_SKIP = {"__init__"}


def _merge_from(module):
    found = False
    for class_attr, name_attr in _MAPPING_ATTRS:
        class_map = getattr(module, class_attr, None)
        if isinstance(class_map, dict) and class_map:
            NODE_CLASS_MAPPINGS.update(class_map)
            name_map = getattr(module, name_attr, None)
            if isinstance(name_map, dict):
                NODE_DISPLAY_NAME_MAPPINGS.update(name_map)
            found = True
    return found


def _load_all():
    from . import Nodes  # the (empty) Nodes package
    loaded, registered = [], []
    for mod_info in pkgutil.iter_modules(Nodes.__path__):
        name = mod_info.name
        if name in _SKIP or name.startswith("_"):
            continue
        try:
            module = importlib.import_module(f".Nodes.{name}", __package__)
        except Exception as e:
            print(f"[norfmare_nodes] '{name}' skipped: {e}")
            traceback.print_exc()
            continue
        loaded.append(name)
        if _merge_from(module):
            registered.append(name)
    print(f"[norfmare_nodes] imported {len(loaded)} module(s); "
          f"{len(registered)} registered nodes; {len(NODE_CLASS_MAPPINGS)} node(s) total.")


_load_all()

WEB_DIRECTORY = "./web/js"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
