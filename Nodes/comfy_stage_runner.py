"""
Norfmare ComfyUI Stage Runner
=============================
Runs an episode in three MODEL-ISOLATED passes over the ComfyUI HTTP API, so each
model loads exactly once instead of thrashing in and out per shot:

    Stage 1  Flux 2 Klein        -> all stills   -> output/01_stills/
    Stage 2  Qwen-Image-Edit     -> cleanup all  -> output/02_clean/
    Stage 3  LTX i2v             -> all videos   -> output/03_video/

Between stages it calls POST /free to unload the model and clear VRAM, so the
next model loads into a clean card instead of fighting a partial eviction.
Hand-off between stages is by file: the runner reads each job's real output path
from /history and feeds it to the next stage's image loader.

SETUP
  1. In ComfyUI build each graph and export it with  "Save (API Format)"
        -> flux_api.json, qwen_api.json, ltx_api.json
  2. Settings > enable node-id badges, then fill in the PATCH map below with the
     node ids you set per shot (the ids are also the top-level keys in the JSON).
  3. Stages 2 and 3 must use a LOAD-IMAGE-FROM-PATH node (e.g. KJNodes
     "Load Image From Path" or comfyui-essentials), because stock LoadImage only
     reads from ComfyUI/input. Point its path field at PATCH[...]["image"].
  4. Fill in SHOTS (one entry per shot) and the paths in CONFIG.
  5. python comfy_stage_runner.py
"""

import os
import json
import time
import uuid
import urllib.request

# ----------------------------------------------------------------------
# CONFIG  -- edit this block
# ----------------------------------------------------------------------
SERVER = "127.0.0.1:8188"
COMFY_OUTPUT_DIR = r"C:\ComfyUI\output"   # where ComfyUI writes Save outputs

WORKFLOWS = {
    "flux": "flux_api.json",
    "qwen": "qwen_api.json",
    "ltx":  "ltx_api.json",
}

STILLS_DIR = "01_stills"   # subfolders under COMFY_OUTPUT_DIR
CLEAN_DIR  = "02_clean"
VIDEO_DIR  = "03_video"

CLEANUP_PROMPT = ("remove any extra or duplicated arms and legs; the character keeps "
                  "exactly one pair of arms and one pair of legs; preserve the design, "
                  "pose, colours, lighting and the rest of the frame unchanged.")

# Which (node_id, input_field) to set per stage. Get node ids from your API JSON
# (top-level keys) or the node-id badges in the UI.
PATCH = {
    "flux": {
        "prompt": ("6",  "text"),             # positive prompt text node
        "chars":  ("20", "selection"),        # NorfmareCharacterRouter 'selection'
        "seed":   ("3",  "seed"),             # KSampler seed
        "save":   ("9",  "filename_prefix"),  # SaveImage prefix
    },
    "qwen": {
        "image":  ("1",  "image"),            # load-from-path node  (input = still)
        "prompt": ("6",  "text"),             # edit instruction
        "save":   ("9",  "filename_prefix"),
    },
    "ltx": {
        "image":  ("1",  "image"),            # load-from-path node  (input = clean still)
        "prompt": ("6",  "text"),             # motion / video prompt
        "save":   ("9",  "filename_prefix"),
    },
}

# One entry per shot. image_prompt -> Flux, video_prompt -> LTX,
# characters -> router. seed 0 = let the sampler randomise.
SHOTS = [
    {
        "id": "shot01",
        "characters": "dorkboy, wizard",
        "seed": 0,
        "image_prompt": "PASTE the v5 image prompt for shot 1 here",
        "video_prompt": "PASTE the v5 video prompt for shot 1 here",
    },
    # ... shot02 ... shot18
]
# ----------------------------------------------------------------------

CLIENT_ID = str(uuid.uuid4())


def _req(path, payload=None, timeout=30):
    url = f"http://{SERVER}{path}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body) if body else {}


def load_graph(name):
    with open(WORKFLOWS[name], "r", encoding="utf-8") as f:
        return json.load(f)


def set_input(graph, node_field, value):
    node_id, field = node_field
    if node_id not in graph:
        raise KeyError(f"node '{node_id}' not in {graph and 'workflow'} -- check the PATCH map / API JSON")
    graph[node_id]["inputs"][field] = value


def submit(graph):
    return _req("/prompt", {"prompt": graph, "client_id": CLIENT_ID})["prompt_id"]


def _output_path(outputs, save_node):
    """Pull the real saved file path out of a /history outputs blob."""
    node_id = save_node[0]
    files = outputs.get(node_id, {})
    items = files.get("images") or files.get("gifs") or files.get("videos") or []
    if not items:  # fall back to any node that produced a file
        for v in outputs.values():
            items = v.get("images") or v.get("gifs") or v.get("videos") or []
            if items:
                break
    if not items:
        return None
    it = items[0]
    return os.path.join(COMFY_OUTPUT_DIR, it.get("subfolder", ""), it["filename"])


def wait_for(prompt_ids, save_node, poll=1.0, timeout=7200):
    """Block until every prompt finishes; return {shot_id: absolute_output_path}."""
    pending = dict(prompt_ids)   # shot_id -> prompt_id
    done = {}
    start = time.time()
    while pending:
        if time.time() - start > timeout:
            raise TimeoutError(f"stage timed out; still pending: {list(pending)}")
        for shot_id, pid in list(pending.items()):
            entry = _req(f"/history/{pid}").get(pid)
            if entry and entry.get("outputs"):
                done[shot_id] = _output_path(entry["outputs"], save_node)
                del pending[shot_id]
                print(f"  done  {shot_id} -> {done[shot_id]}")
        if pending:
            time.sleep(poll)
    return done


def free_memory():
    try:
        _req("/free", {"unload_models": True, "free_memory": True})
        print("  [free] unloaded models + cleared VRAM\n")
    except Exception as e:
        print(f"  [free] warning: {e}\n")


# ---- stages -----------------------------------------------------------

def stage_flux():
    print(f"=== STAGE 1: Flux  ({len(SHOTS)} shots) ===")
    p = PATCH["flux"]
    ids = {}
    for shot in SHOTS:
        g = load_graph("flux")
        set_input(g, p["prompt"], shot["image_prompt"])
        set_input(g, p["chars"], shot["characters"])
        set_input(g, p["seed"], shot.get("seed", 0))
        set_input(g, p["save"], f"{STILLS_DIR}/{shot['id']}")
        ids[shot["id"]] = submit(g)
        print(f"  queued {shot['id']}")
    out = wait_for(ids, p["save"])
    free_memory()
    return out


def stage_qwen(stills):
    print("=== STAGE 2: Qwen-Image-Edit cleanup ===")
    p = PATCH["qwen"]
    ids = {}
    for shot in SHOTS:
        still = stills.get(shot["id"])
        if not still:
            print(f"  skip {shot['id']} (no still)")
            continue
        g = load_graph("qwen")
        set_input(g, p["image"], still)
        set_input(g, p["prompt"], CLEANUP_PROMPT)
        set_input(g, p["save"], f"{CLEAN_DIR}/{shot['id']}")
        ids[shot["id"]] = submit(g)
        print(f"  queued {shot['id']}")
    out = wait_for(ids, p["save"])
    free_memory()
    return out


def stage_ltx(cleans):
    print("=== STAGE 3: LTX i2v ===")
    p = PATCH["ltx"]
    ids = {}
    for shot in SHOTS:
        clean = cleans.get(shot["id"])
        if not clean:
            print(f"  skip {shot['id']} (no clean still)")
            continue
        g = load_graph("ltx")
        set_input(g, p["image"], clean)
        set_input(g, p["prompt"], shot["video_prompt"])
        set_input(g, p["save"], f"{VIDEO_DIR}/{shot['id']}")
        ids[shot["id"]] = submit(g)
        print(f"  queued {shot['id']}")
    out = wait_for(ids, p["save"])
    free_memory()
    return out


def main():
    t0 = time.time()
    stills = stage_flux()
    cleans = stage_qwen(stills)
    videos = stage_ltx(cleans)
    print(f"Finished in {time.time() - t0:.0f}s")
    for s in SHOTS:
        print(f"  {s['id']}: {videos.get(s['id'], '—')}")


if __name__ == "__main__":
    main()
