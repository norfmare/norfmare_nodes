"""Norfmare Nodes for ComfyUI."""

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


def _merge(class_map, name_map):
    NODE_CLASS_MAPPINGS.update(class_map)
    NODE_DISPLAY_NAME_MAPPINGS.update(name_map)


try:
    from .Nodes import audio_nodes, media_nodes
    _merge(audio_nodes.NODE_CLASS_MAPPINGS, audio_nodes.NODE_DISPLAY_NAME_MAPPINGS)
    _merge(media_nodes.NODE_CLASS_MAPPINGS, media_nodes.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e:
    print(f"[norfmare_nodes] audio/media skipped: {e}")

try:
    from .Nodes.norfmare_humming_nodes import (
        NORFMARE_HUMMING_NODE_CLASS_MAPPINGS as _hum_classes,
        NORFMARE_HUMMING_NODE_DISPLAY_NAME_MAPPINGS as _hum_names,
    )
    _merge(_hum_classes, _hum_names)
except Exception as e:
    print(f"[norfmare_nodes] humming skipped: {e}")

try:
    from .Nodes.beat_sync_speech import (
        NODE_CLASS_MAPPINGS as _bss_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _bss_names,
    )
    _merge(_bss_classes, _bss_names)
except Exception as e:
    print(f"[norfmare_nodes] beat_sync_speech skipped: {e}")

try:
    from .Nodes.video_nodes import (
        NODE_CLASS_MAPPINGS as _video_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _video_names,
    )
    _merge(_video_classes, _video_names)
except Exception as e:
    print(f"[norfmare_nodes] video skipped: {e}")

try:
    from .Nodes.character_router import (
        NODE_CLASS_MAPPINGS as _cr_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _cr_names,
    )
    _merge(_cr_classes, _cr_names)
except Exception as e:
    print(f"[norfmare_nodes] character_router skipped: {e}")

try:
    from .Nodes.aroll_nodes import (
        NODE_CLASS_MAPPINGS as _aroll_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _aroll_names,
    )
    _merge(_aroll_classes, _aroll_names)
except Exception as e:
    print(f"[norfmare_nodes] aroll skipped: {e}")

try:
    from .Nodes.stage_gate import (
        NODE_CLASS_MAPPINGS as _sg_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _sg_names,
    )
    _merge(_sg_classes, _sg_names)
except Exception as e:
    print(f"[norfmare_nodes] stage_gate skipped: {e}")

try:
    from .Nodes.vlm_judge import (
        NODE_CLASS_MAPPINGS as _vj_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _vj_names,
    )
    _merge(_vj_classes, _vj_names)
except Exception as e:
    print(f"[norfmare_nodes] vlm_judge skipped: {e}")

try:
    from .Nodes.candidate_select import (
        NODE_CLASS_MAPPINGS as _cs_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _cs_names,
    )
    _merge(_cs_classes, _cs_names)
except Exception as e:
    print(f"[norfmare_nodes] candidate_select skipped: {e}")

try:
    from .Nodes.voice_router import (
        NODE_CLASS_MAPPINGS as _vr_classes,
        NODE_DISPLAY_NAME_MAPPINGS as _vr_names,
    )
    _merge(_vr_classes, _vr_names)
except Exception as e:
    print(f"[norfmare_nodes] voice_router skipped: {e}")

WEB_DIRECTORY = "./web/js"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
