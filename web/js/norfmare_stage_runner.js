// norfmare_stage_runner.js  -- Norfmare front-end extension
// ----------------------------------------------------------------------------
// Runs your workflow in STAGES from a single click. You put each stage in a
// group whose title STARTS WITH A NUMBER, e.g. "1 Flux stills", "2 LTX video".
// Triggering it mutes every numbered group except #1 and queues, then when
// that stage's queue empties it mutes #1, unmutes #2, queues again, and so on
// through all numbered groups. One click, hands-off, one model at a time.
//
// CHANGE FROM PREVIOUS VERSION: no more permanent floating button on screen.
// Trigger it by right-clicking empty canvas -> "Norfmare: Run Stages".
//
// WHY A NODE CAN'T DO THIS: ComfyUI reads group/mute state when a run STARTS, so
// nothing executing mid-run can change what that run does. The sequencing has to
// live in the front-end and drive the queue between runs -- which is what this does.
//
// REQUIRED GRAPH RULES (this is what makes group-muting actually work):
//   1. Each stage's nodes go inside its own numbered group ("1 ...", "2 ...").
//   2. Shared loaders that BOTH stages need (checkpoint/VAE/CLIP) must sit
//      OUTSIDE every numbered group, or muting one stage will mute them too.
//   3. Stages hand off by DISK, not wires: stage 1 saves stills to a folder
//      (NumberedImageSaver), stage 2 reads them (FolderImageLoader). Don't wire
//      a muted stage's output into an active stage -- the active stage would lose
//      its input. Disk hand-off is the whole point of staging.
//
// Install: drop this in  norfmare_nodes/web/js/  (overwrite the old file) and
// restart ComfyUI. The pack's __init__.py already sets WEB_DIRECTORY = "./web/js",
// so it loads automatically.
// ----------------------------------------------------------------------------

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ---- config (edit if you like) ---------------------------------------------
const RUNS_PER_STAGE = 0;          // 0 = read ComfyUI's batch count (fallback 1). Or hardcode e.g. 18.
const STAGE_TITLE = /^\s*(\d+(?:\.\d+)?)/;   // groups whose title starts with a number are stages
const MODE_ACTIVE = 0;
const MODE_MUTE = 2;               // 2 = "never" (don't execute). 4 would be bypass/passthrough.
// ----------------------------------------------------------------------------

let running = false;
let stages = [];
let idx = 0;
let prevRemaining = 0;

function getGroups() {
  const g = app.graph;
  return g._groups || g.groups || [];
}

function nodesInGroup(group) {
  // Prefer the engine's own computation; fall back to bounding-box overlap.
  try {
    if (typeof group.recomputeInsideNodes === "function") {
      group.recomputeInsideNodes();
      if (group._nodes && group._nodes.length) return group._nodes;
    }
  } catch (e) { /* fall through */ }
  const b = group.bounding || group._bounding;
  if (!b) return [];
  const [gx, gy, gw, gh] = b;
  const out = [];
  for (const n of (app.graph._nodes || [])) {
    if (!n.pos) continue;
    const [nx, ny] = n.pos;
    if (nx >= gx && ny >= gy && nx <= gx + gw && ny <= gy + gh) out.push(n);
  }
  return out;
}

function stageGroups() {
  const gs = getGroups().filter((g) => STAGE_TITLE.test(g.title || ""));
  gs.sort((a, b) => parseFloat(a.title.match(STAGE_TITLE)[1]) - parseFloat(b.title.match(STAGE_TITLE)[1]));
  return gs;
}

function setActiveStage(activeIndex) {
  stages.forEach((grp, i) => {
    const mode = i === activeIndex ? MODE_ACTIVE : MODE_MUTE;
    for (const n of nodesInGroup(grp)) n.mode = mode;
  });
  app.graph.setDirtyCanvas(true, true);
}

function restoreAll() {
  stages.forEach((grp) => { for (const n of nodesInGroup(grp)) n.mode = MODE_ACTIVE; });
  app.graph.setDirtyCanvas(true, true);
}

function runsPerStage() {
  if (RUNS_PER_STAGE > 0) return RUNS_PER_STAGE;
  const v = app.ui?.batchCount?.value ?? app.ui?.batchCount;
  const n = parseInt(v, 10);
  return Number.isFinite(n) && n > 0 ? n : 1;
}

async function startStage() {
  setActiveStage(idx);
  const n = runsPerStage();
  console.log(`[Norfmare StageRunner] stage ${idx + 1}/${stages.length}: "${stages[idx].title}" x${n}`);
  try {
    await app.queuePrompt(0, n);   // 0 = back of queue, n = number of runs
  } catch (e) {
    console.error("[Norfmare StageRunner] queue failed, aborting:", e);
    finish();
  }
}

function advance() {
  idx += 1;
  if (idx < stages.length) {
    setTimeout(startStage, 300);   // small settle before re-queue
  } else {
    finish();
  }
}

function finish() {
  restoreAll();
  running = false;
  prevRemaining = 0;
  idx = 0;
  console.log("[Norfmare StageRunner] all stages done; groups restored.");
}

function onStatus(e) {
  if (!running) return;
  const remaining = e?.detail?.exec_info?.queue_remaining ?? 0;
  // advance when the queue drains (was >0, now 0) -> current stage's batch finished
  if (prevRemaining > 0 && remaining === 0) advance();
  prevRemaining = remaining;
}

function runStages() {
  if (running) { console.log("[Norfmare StageRunner] already running."); return; }
  stages = stageGroups();
  if (stages.length < 2) {
    alert("Norfmare StageRunner needs at least two groups whose titles start with a number, e.g. \"1 Flux\" and \"2 LTX\".");
    return;
  }
  running = true;
  idx = 0;
  prevRemaining = 0;
  startStage();
}

app.registerExtension({
  name: "Norfmare.StageRunner",
  async setup() {
    api.addEventListener("status", onStatus);

    // No floating button anymore. Add a right-click canvas menu entry instead,
    // so the feature is there when you need it and invisible the rest of the time.
    const canvasProto = app.canvas?.constructor?.prototype;
    if (canvasProto && typeof canvasProto.getCanvasMenuOptions === "function") {
      const origGetCanvasMenuOptions = canvasProto.getCanvasMenuOptions;
      canvasProto.getCanvasMenuOptions = function (...args) {
        const options = origGetCanvasMenuOptions.apply(this, args);
        options.push(null, {
          content: running ? "⏳ Norfmare: Stages running..." : "▶ Norfmare: Run Stages",
          disabled: running,
          callback: () => runStages(),
        });
        return options;
      };
      console.log("[Norfmare StageRunner] loaded. Right-click empty canvas -> \"Run Stages\". Name groups \"1 ...\", \"2 ...\".");
    } else {
      // Fallback in case ComfyUI's canvas API changes shape: keep it reachable from devtools.
      window.NorfmareRunStages = runStages;
      console.warn("[Norfmare StageRunner] couldn't hook the canvas menu; call window.NorfmareRunStages() from the console instead.");
    }
  },
});
