// Norfmare EditableMarkup auto-fill
//
// Pushes the backend-emitted text (ui.text) back into the node's
// `edited_markup` widget so the box auto-fills with the fresh transcript
// the first time you queue (and re-fills when the source audio changes).
//
// User edits are preserved by the backend logic - this JS only runs when
// the backend explicitly says "refill".

import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "norfmare.EditableMarkup",

    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "EditableMarkup") return;

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);

            if (!message || !message.text) return;
            const newText = Array.isArray(message.text) ? message.text[0] : message.text;
            if (newText == null) return;

            // Find the edited_markup widget on this node and update it.
            const widget = this.widgets?.find(w => w.name === "edited_markup");
            if (!widget) return;

            if (widget.value === newText) return;
            widget.value = newText;

            // Force a redraw so the new text shows up immediately.
            this.setDirtyCanvas(true, true);

            // Some ComfyUI versions also want a "value changed" callback fired
            // so the widget persists its new value into the workflow state.
            widget.callback?.(newText);
        };
    },
});
