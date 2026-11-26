import { app } from "../../scripts/app.js";

// Rebuilds the CSVPromptBuilder node's widget set in the browser whenever
// the csv_file widget changes: one mode/value/weight combo per CSV column,
// plus a separator string between adjacent columns.
//
// The backend (csv_prompt/csv_prompt_builder.py) accepts the dynamically
// created widgets via a ContainsAnyDict optional input, and exposes:
//   GET /api/rapidfire/csv_columns?file=... -> [{name, values[]}, ...]
// csv_file is free text: bare filenames resolve in csv_prompt/prompt_sets/,
// anything else is treated as a path (relative or absolute).

const NODE_ID = "CSVPromptBuilder";
const API_COLUMNS = "/api/rapidfire/csv_columns";
const API_LOG_PUSH = "/api/rapidfire/csv_log_push";

// Print to browser devtools AND forward to the ComfyUI (Windows) console,
// so the whole trace lives in one place. Tag: [rf-csv].
function log(msg, err = null) {
  const line = `[rf-csv][js] ${msg}` + (err !== null ? ` :: ${err}` : "");
  console.log(line);
  try {
    fetch(API_LOG_PUSH, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ msg: line.slice(0, 500) }),
    }).catch(() => {});
  } catch (e) { /* never let logging break the node */ }
}

const MODES = ["Fixed", "Randomize", "Follow", "Cycle"];
const columnsCache = new Map(); // csv_file -> [{name, values}]

// Fires the moment the browser evaluates this file. If this line never
// reaches the console, the extension was never fetched/loaded at all —
// a server-side or stale-page problem, not a code problem.
log("extension module loaded into browser");

async function fetchColumns(csvFile) {
  if (columnsCache.has(csvFile)) return columnsCache.get(csvFile);
  const r = await fetch(`${API_COLUMNS}?file=${encodeURIComponent(csvFile)}`);
  if (!r.ok) throw new Error(`csv_columns request failed: ${r.status}`);
  const cols = await r.json();
  columnsCache.set(csvFile, cols);
  log(`fetched columns for ${csvFile}: [${cols.map((c) => c.name).join(", ")}]`);
  return cols;
}

// Apply a workflow-saved value to a freshly built widget. If the value no
// longer exists in the combo (the csv changed), fall back to the default.
function applyValue(widget, savedValues, fallback) {
  if (!(widget.name in savedValues)) return;
  const value = savedValues[widget.name];
  const values = widget.options?.values;
  if (Array.isArray(values) && !values.includes(value)) {
    log(`saved value for ${widget.name} no longer valid (${JSON.stringify(value)}); reset to ${fallback}`);
    widget.value = fallback;
  } else {
    widget.value = value;
  }
}

// Rebuild all dynamic widgets for the node's current csv_file value.
// A per-node token makes a stale async rebuild a no-op when the user
// switched csvs while the fetch was in flight.
async function rebuild(node, savedValues = {}) {
  node._rf_rebuild_token = (node._rf_rebuild_token ?? 0) + 1;
  const token = node._rf_rebuild_token;

  const csvWidget = node.widgets?.find((w) => w.name === "csv_file");
  const csvFile = csvWidget?.value;
  log(`rebuild node=${node.id} csv=${JSON.stringify(csvFile)}`);

  let cols = [];
  if (csvFile) {
    cols = await fetchColumns(csvFile).catch((e) => {
      log(`rebuild: columns fetch failed, node stays static`, e);
      return null;
    });
  }
  if (node._rf_rebuild_token !== token) {
    log(`rebuild: stale token (token=${token} now=${node._rf_rebuild_token}); skipped`);
    return;
  }
  if (!Array.isArray(cols)) return;

  for (const w of node._rf_dynamic_widgets ?? []) node.removeWidget(w);
  node._rf_dynamic_widgets = [];

  cols.forEach((col, i) => {
    // mirror the old generated nodes' defaults: col0 cycles, col1 randomizes
    const defaultMode = i === 0 ? "Cycle" : i === 1 ? "Randomize" : "Fixed";
    node._rf_dynamic_widgets.push(
      node.addCustomWidget({
        name: `${col.name}_mode`,
        type: "combo",
        value: defaultMode,
        options: { values: MODES },
      }),
      node.addCustomWidget({
        name: `${col.name}_val`,
        type: "combo",
        value: "None",
        options: { values: ["None", ...col.values] },
      }),
      node.addCustomWidget({
        name: `${col.name}_weight`,
        type: "number",
        value: 1.0,
        options: { min: 0, max: 5, step: 0.01, precision: 2 },
      })
    );
    if (i < cols.length - 1) {
      node._rf_dynamic_widgets.push(
        node.addCustomWidget({
          name: `${col.name}_to_${cols[i + 1].name}`,
          type: "string",
          value: ", ",
        })
      );
    }
  });

  for (const w of node._rf_dynamic_widgets) {
    applyValue(w, savedValues, w.value);
  }
  node.setSize(node.computeSize());
  // full UI state after rebuild: every widget name=value, so a mismatch
  // between what the browser shows and what it sends is visible directly
  const state = (node.widgets ?? [])
    .map((w) => `${w.name}=${JSON.stringify(w.value)}`)
    .join(" | ");
  log(`rebuild done: ${node._rf_dynamic_widgets.length} dynamic; state: ${state}`);
}

app.registerExtension({
  name: "RapidFire.CSVPromptBuilder",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_ID) return;

    // instrumentation (app-level, patch once): log our node's payload in the
    // full queued prompt - the authoritative "what the browser sends" record
    if (!app._rf_gtp_patched && typeof app.graphToPrompt === "function") {
      const orig = app.graphToPrompt.bind(app);
      app.graphToPrompt = async function () {
        const res = await orig.apply(this, arguments);
        try {
          const entries = Object.entries(res?.[1] ?? {}).filter(([, v]) => v?.class_type === NODE_ID);
          if (entries.length) {
            log(`queued payload: ` + JSON.stringify(Object.fromEntries(entries)).slice(0, 1200));
          }
        } catch (e) {
          log("queued payload (unserializable)");
        }
        return res;
      };
      app._rf_gtp_patched = true;
      log("app.graphToPrompt hooked for queue-payload logging");
    }

    const proto = nodeType.prototype;

    const origOnCreated = proto.onCreated;
    proto.onCreated = function () {
      if (origOnCreated) origOnCreated.apply(this, arguments);
      this._rf_dynamic_widgets = [];
      log(`onCreated node=${this.id} title=${this.title}`);
      rebuild(this);
    };

    // instrumentation: log the exact dict the frontend sends to the server
    // for this node when a prompt is queued
    const origSerialize = proto.serialize;
    proto.serialize = function (obj) {
      const result = origSerialize ? origSerialize.apply(this, arguments) : obj;
      try {
        log(`serialize node=${this.id}: ` + JSON.stringify(result).slice(0, 900));
      } catch (e) {
        log(`serialize (unserializable) node=${this.id}`);
      }
      return result;
    };

    const origOnConfigure = proto.onConfigure;
    proto.onConfigure = function (params) {
      if (origOnConfigure) origOnConfigure.apply(this, arguments);
      // saved values are only meaningful on workflow load; apply once, then
      // clear so later keystrokes don't snap widgets back
      const saved = params?.widgets_values ?? {};
      log(`onConfigure node=${this.id} saved_values=${Object.keys(saved).length} keys`);
      rebuild(this, saved);
    };

    const origOnWidgetChanged = proto.onWidgetChanged;
    proto.onWidgetChanged = function (e) {
      if (origOnWidgetChanged) origOnWidgetChanged.apply(this, arguments);
      const name = e?.widget?.name ?? e?.name;
      const value = e?.widget?.value;
      log(`widget changed: ${name} = ${JSON.stringify(value)}`);
      if (name === "csv_file") {
        // csv_file is free text: this fires per keystroke, so debounce
        clearTimeout(this._rf_debounce);
        this._rf_debounce = setTimeout(() => rebuild(this), 300);
      }
    };
  },
});
