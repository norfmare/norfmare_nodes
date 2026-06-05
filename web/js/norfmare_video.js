import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/* =========================================================================
 * Norfmare Video — frontend widgets
 *   1. Transcript Editor: searchable, click-to-remove segment list
 *   2. Load Video: drag-drop / upload a file (fills video_path)
 *   3. Export Video: shows the absolute output path after running
 * ========================================================================= */

function fmtTime(sec) {
  sec = Math.max(0, sec || 0);
  const ms = Math.round((sec - Math.floor(sec)) * 1000);
  let s = Math.floor(sec);
  const h = Math.floor(s / 3600); s -= h * 3600;
  const m = Math.floor(s / 60); s -= m * 60;
  const p = (n, w = 2) => String(n).padStart(w, "0");
  return `${p(h)}:${p(m)}:${p(s)}.${p(ms, 3)}`;
}

/* ----------------------------- 1. Editor ------------------------------- */

function buildEditorWidget(node) {
  const wrap = document.createElement("div");
  wrap.style.cssText =
    "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;" +
    "box-sizing:border-box;padding:6px;font-family:sans-serif;font-size:12px;color:#ddd;";

  // search row
  const searchRow = document.createElement("div");
  searchRow.style.cssText = "display:flex;gap:6px;align-items:center;";
  const search = document.createElement("input");
  search.type = "text";
  search.placeholder = "search text (e.g. um, uh, øh)…";
  search.style.cssText =
    "flex:1;background:#1a1a1a;border:1px solid #444;border-radius:4px;" +
    "color:#eee;padding:4px 6px;font-size:12px;";
  const removeMatches = document.createElement("button");
  removeMatches.textContent = "Remove all matches";
  removeMatches.style.cssText =
    "background:#5a2a2a;border:1px solid #844;border-radius:4px;color:#fdd;" +
    "padding:4px 8px;cursor:pointer;font-size:12px;white-space:nowrap;";
  const clearBtn = document.createElement("button");
  clearBtn.textContent = "Reset";
  clearBtn.style.cssText =
    "background:#2a2a2a;border:1px solid #555;border-radius:4px;color:#ccc;" +
    "padding:4px 8px;cursor:pointer;font-size:12px;";
  searchRow.append(search, removeMatches, clearBtn);

  const status = document.createElement("div");
  status.style.cssText = "color:#888;font-size:11px;";

  const list = document.createElement("div");
  list.style.cssText =
    "flex:1;overflow-y:auto;border:1px solid #333;border-radius:4px;" +
    "background:#141414;min-height:120px;";

  wrap.append(searchRow, status, list);

  // state
  node._nv_segments = node._nv_segments || [];
  node._nv_removed = node._nv_removed || new Set();

  function findEditsWidget() {
    return (node.widgets || []).find((w) => w.name === "edits_json");
  }

  function syncToWidget() {
    const w = findEditsWidget();
    if (w) {
      w.value = JSON.stringify({ removed: Array.from(node._nv_removed).sort((a, b) => a - b) });
    }
    status.textContent =
      `${node._nv_segments.length} segments · ${node._nv_removed.size} marked for removal`;
  }

  function render() {
    const q = search.value.trim().toLowerCase();
    list.innerHTML = "";
    node._nv_segments.forEach((seg, i) => {
      const text = (seg.text || "").trim();
      if (q && !text.toLowerCase().includes(q)) return;
      const row = document.createElement("div");
      const removed = node._nv_removed.has(i);
      row.style.cssText =
        "display:flex;gap:8px;padding:4px 6px;cursor:pointer;border-bottom:1px solid #222;" +
        (removed ? "opacity:0.5;background:#2a1414;" : "");
      const tc = document.createElement("span");
      tc.textContent = `[${fmtTime(seg.start)}]`;
      tc.style.cssText = "color:#7aa;white-space:nowrap;font-variant-numeric:tabular-nums;";
      const tx = document.createElement("span");
      tx.textContent = text;
      tx.style.cssText = "flex:1;" + (removed ? "text-decoration:line-through;" : "");
      row.append(tc, tx);
      row.onclick = () => {
        if (node._nv_removed.has(i)) node._nv_removed.delete(i);
        else node._nv_removed.add(i);
        syncToWidget();
        render();
      };
      list.appendChild(row);
    });
    if (!node._nv_segments.length) {
      const empty = document.createElement("div");
      empty.style.cssText = "padding:10px;color:#777;";
      empty.textContent = "Run the graph once to load the transcript, then edit here.";
      list.appendChild(empty);
    }
  }

  search.oninput = render;
  removeMatches.onclick = () => {
    const q = search.value.trim().toLowerCase();
    if (!q) return;
    node._nv_segments.forEach((seg, i) => {
      if ((seg.text || "").toLowerCase().includes(q)) node._nv_removed.add(i);
    });
    syncToWidget();
    render();
  };
  clearBtn.onclick = () => {
    node._nv_removed.clear();
    syncToWidget();
    render();
  };

  node._nv_setTranscript = (segments) => {
    node._nv_segments = Array.isArray(segments) ? segments : [];
    // drop removed indices that no longer exist
    node._nv_removed = new Set(
      Array.from(node._nv_removed).filter((i) => i < node._nv_segments.length)
    );
    syncToWidget();
    render();
  };
  node._nv_rerender = render;

  render();
  syncToWidget();
  return wrap;
}

/* ----------------------------- registration ---------------------------- */

app.registerExtension({
  name: "norfmare.video",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    /* ---- Transcript Editor ---- */
    if (nodeData.name === "TranscriptEditorNorfmare") {
      const onCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        onCreated?.apply(this, arguments);
        const el = buildEditorWidget(this);
        this.addDOMWidget("nv_editor", "transcript_editor", el, {
          serialize: false,
          getValue: () => "",
          setValue: () => {},
        });
        // hide the raw edits_json textarea (we drive it from the widget)
        const ew = (this.widgets || []).find((w) => w.name === "edits_json");
        if (ew) {
          ew.type = "hidden";
          ew.computeSize = () => [0, -4];
        }
        this.size = [380, 360];
        // restore segments saved in the workflow, if any
        if (this._nv_savedSegments) this._nv_setTranscript(this._nv_savedSegments);
      };

      const onExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        onExecuted?.apply(this, arguments);
        try {
          const raw = message?.transcript?.[0];
          if (raw) {
            const segs = JSON.parse(raw);
            this._nv_savedSegments = segs;
            this._nv_setTranscript?.(segs);
          }
        } catch (e) {
          console.error("[norfmare] could not parse transcript:", e);
        }
      };

      // persist the loaded transcript inside the saved workflow
      const onSerialize = nodeType.prototype.onSerialize;
      nodeType.prototype.onSerialize = function (o) {
        onSerialize?.apply(this, arguments);
        o._nv_savedSegments = this._nv_savedSegments || [];
      };
      const onConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function (o) {
        onConfigure?.apply(this, arguments);
        if (o?._nv_savedSegments?.length) {
          this._nv_savedSegments = o._nv_savedSegments;
          this._nv_setTranscript?.(o._nv_savedSegments);
        }
      };
    }

    /* ---- Load Video / Load Audio: drag-drop + upload ---- */
    if (nodeData.name === "VideoLoaderNorfmare" || nodeData.name === "LoadAudioNorfmare") {
      const isAudio = nodeData.name === "LoadAudioNorfmare";
      const pathWidget = isAudio ? "audio_path" : "video_path";
      const accept = isAudio ? "audio/*" : "video/*";
      const label = isAudio ? "🎵 Drop or choose audio" : "📁 Drop or choose a video";
      const onCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        onCreated?.apply(this, arguments);
        const node = this;
        const setPath = (name) => {
          const w = (node.widgets || []).find((x) => x.name === pathWidget);
          if (w) { w.value = name; node.setDirtyCanvas(true, true); }
        };
        const uploadFile = async (file) => {
          const body = new FormData();
          body.append("image", file);   // ComfyUI's /upload/image accepts any file
          body.append("overwrite", "true");
          try {
            const resp = await api.fetchApi("/upload/image", { method: "POST", body });
            if (resp.status === 200) {
              const data = await resp.json();
              setPath(data.subfolder ? `${data.subfolder}/${data.name}` : data.name);
            } else {
              console.error("[norfmare] upload failed:", resp.status);
            }
          } catch (e) {
            console.error("[norfmare] upload error:", e);
          }
        };
        const btn = document.createElement("button");
        btn.textContent = label;
        btn.style.cssText =
          "width:100%;background:#222;border:1px dashed #555;border-radius:6px;" +
          "color:#ccc;padding:10px;cursor:pointer;font-size:12px;";
        const picker = document.createElement("input");
        picker.type = "file";
        picker.accept = accept;
        picker.style.display = "none";
        picker.onchange = () => { if (picker.files[0]) uploadFile(picker.files[0]); };
        btn.onclick = () => picker.click();
        const box = document.createElement("div");
        box.append(btn, picker);
        node.addDOMWidget("nv_upload", "upload", box, { serialize: false });

        node.onDragOver = function () { return true; };
        node.onDragDrop = function (e) {
          const f = e?.dataTransfer?.files?.[0];
          if (f) { uploadFile(f); return true; }
          return false;
        };
      };
    }

    /* ---- Chatbot Prompt / Shorts Prompt / Shorts Build: show text in a box ---- */
    if (["ChatbotPromptNorfmare", "ShortsPromptNorfmare", "ShortsBuildNorfmare"].includes(nodeData.name)) {
      const onCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        onCreated?.apply(this, arguments);
        const ta = document.createElement("textarea");
        ta.readOnly = true;
        ta.placeholder = "Run the graph — the prompt to paste into your chatbot appears here.";
        ta.style.cssText =
          "width:100%;height:100%;box-sizing:border-box;resize:none;" +
          "background:#141414;border:1px solid #333;border-radius:4px;color:#cdd;" +
          "font-family:monospace;font-size:11px;padding:6px;";
        ta.onclick = () => ta.select();
        this.addDOMWidget("nv_prompt", "prompt", ta, { serialize: false });
        this._nv_promptEl = ta;
        this.size = [420, 320];
      };
      const onExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        onExecuted?.apply(this, arguments);
        const t = message?.text?.[0];
        if (t && this._nv_promptEl) this._nv_promptEl.value = t;
      };
    }

    /* ---- Export Video: show the output path ---- */
    if (nodeData.name === "ExportVideoNorfmare") {
      const onExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        onExecuted?.apply(this, arguments);
        const path = message?.path?.[0];
        if (!path) return;
        let w = (this.widgets || []).find((x) => x.name === "nv_out_path");
        if (!w) {
          const el = document.createElement("div");
          el.style.cssText =
            "width:100%;box-sizing:border-box;padding:6px;font-size:11px;color:#9d9;" +
            "background:#141414;border:1px solid #333;border-radius:4px;word-break:break-all;";
          w = this.addDOMWidget("nv_out_path", "output_path", el, { serialize: false });
          w._el = el;
        }
        w._el.textContent = "✓ " + path;
        this.setDirtyCanvas(true, true);
      };
    }
  },
});
