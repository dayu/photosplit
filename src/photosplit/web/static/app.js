// The photosplit page. Plain JavaScript, no libraries, no build step.
//
// Box coordinates are always full-resolution scan pixels, the same as
// model.PhotoBox: center [x, y], width, height, angle in degrees within
// [-45, 45] (positive means turned clockwise on screen), and turn (0, 90,
// 180 or 270), an extra clockwise turn applied to the straightened photo.
// The SVG overlay uses a viewBox in scan pixels, so boxes are drawn with
// their scan coordinates and only the mouse position needs converting.

"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const HANDLE_PX = 9;          // handle size on screen, in screen pixels
const ROTATE_GAP_PX = 28;     // distance of the tilt handle above the box
const MIN_BOX_PX = 4;         // smallest box side on screen when drawing
const MAX_ZOOM = 4;           // largest zoom, in screen pixels per view pixel

const $ = (id) => document.getElementById(id);

const app = {
  outDir: "",
  defaultDpi: null,
  scans: [],             // entries from /api/state
  drafts: new Map(),     // scan id -> {boxes, dpi, dirty, edited, version}
  // scan id -> the dpi of the last save or restore of that scan. A scan
  // whose dpi box differs from it has an unsaved change.
  savedDpi: new Map(),
  cur: null,             // the open scan: {id, detail, draft, selected}
  openToken: 0,
  zoom: 1,
  fitMode: true,
  drawMode: false,
  drag: null,
  checkSeq: 0,
  checkTimer: null,
  cropSeq: 0,
  cropTimer: null,
  cropUrl: null,
  saveAllForce: false,
  uploading: 0,
  stopped: false,
  busy: false,
  // scan id -> the promise of a dpi change still running for that scan.
  // Anything that reads boxes to save them waits for it first.
  dpiUpdates: new Map(),
  messageKind: null,     // what the shown message is about, e.g. "check"
};

// ---------- small helpers ----------

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) {
    if (c === null || c === undefined) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function svg(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  return node;
}

function listBlock(title, items, cls) {
  const ul = el("ul");
  for (const item of items) ul.append(el("li", null, item));
  return el("div", { class: cls || "" }, el("strong", null, title), ul);
}

// kind names what an error is about ("check", "crop"), so a later success
// of the same kind can clear it.
function showMessage(text, isError, kind) {
  const box = $("message");
  app.messageKind = text ? kind || null : null;
  if (!text) {
    box.hidden = true;
    box.textContent = "";
    return;
  }
  box.hidden = false;
  box.textContent = text;
  box.classList.toggle("error", !!isError);
}

function clearMessage(kind) {
  if (app.messageKind === kind) showMessage("");
}

async function api(method, path, body, rawBody) {
  const opts = { method, headers: {} };
  if (rawBody !== undefined) {
    opts.body = rawBody;
    opts.headers["Content-Type"] = "application/octet-stream";
  } else if (body !== undefined) {
    opts.body = JSON.stringify(body);
    opts.headers["Content-Type"] = "application/json";
  }
  let resp;
  try {
    resp = await fetch(path, opts);
  } catch (err) {
    throw new Error("Could not reach photosplit. Is it still running?");
  }
  const type = resp.headers.get("Content-Type") || "";
  if (!resp.ok) {
    let text = `${resp.status} ${resp.statusText}`;
    if (type.includes("json")) {
      try {
        const data = await resp.json();
        if (data && data.error) text = data.error;
      } catch (err) { /* keep the status text */ }
    }
    throw new Error(text);
  }
  if (type.includes("json")) return resp.json();
  return resp.blob();
}

function round(value, digits) {
  const f = Math.pow(10, digits);
  return Math.round(value * f) / f;
}

function copyBox(b) {
  return {
    center: [b.center[0], b.center[1]],
    width: b.width,
    height: b.height,
    angle: b.angle,
    turn: b.turn || 0,
    warnings: (b.warnings || []).slice(),
    doubts: (b.doubts || []).slice(),
    size_in: b.size_in ? b.size_in.slice() : null,
  };
}

// Values are sent unrounded: the server spots a box the user did not
// change by comparing it with the detected box, so it must come back exact.
function apiBox(b) {
  return {
    center: [b.center[0], b.center[1]],
    width: b.width,
    height: b.height,
    angle: b.angle,
    turn: b.turn || 0,
  };
}

// Bring the angle back into [-45, 45]. Swapping width and height describes
// the same rectangle with an angle 90 degrees away; the straightened photo
// then comes out turned by 90 degrees, so turn changes to undo that.
function normalizeBox(b) {
  let a = b.angle;
  while (a > 45) {
    a -= 90;
    [b.width, b.height] = [b.height, b.width];
    b.turn = (b.turn + 270) % 360;
  }
  while (a < -45) {
    a += 90;
    [b.width, b.height] = [b.height, b.width];
    b.turn = (b.turn + 90) % 360;
  }
  b.angle = round(a, 3);
  return b;
}

// Same math as PhotoBox.corners: top-left, top-right, bottom-right,
// bottom-left, named by where each corner lands after straightening.
function corners(b) {
  const a = (b.angle * Math.PI) / 180;
  const c = Math.cos(a), s = Math.sin(a);
  const hw = b.width / 2, hh = b.height / 2;
  const [cx, cy] = b.center;
  return [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].map(
    ([dx, dy]) => [cx + dx * c - dy * s, cy + dx * s + dy * c]
  );
}

// Turn a move on screen (scan pixels) into the box's own frame.
function toLocal(b, dx, dy) {
  const a = (b.angle * Math.PI) / 180;
  const c = Math.cos(a), s = Math.sin(a);
  return [dx * c + dy * s, -dx * s + dy * c];
}

function toWorld(b, lx, ly) {
  const a = (b.angle * Math.PI) / 180;
  const c = Math.cos(a), s = Math.sin(a);
  return [lx * c - ly * s, lx * s + ly * c];
}

function boxIsBad(b) {
  const scanDoubts = app.cur && app.cur.detail.scan_doubts;
  return (b.doubts && b.doubts.length > 0) || (scanDoubts && scanDoubts.length > 0);
}

// Mark a draft as changed. version goes up on every change, so a request
// can tell whether the user changed something while it ran.
function markDirty(draft) {
  draft.dirty = true;
  draft.version = (draft.version || 0) + 1;
}

// The dpi a draft would send to the server, or null for none.
function draftDpi(draft) {
  const v = draft ? draft.dpi : null;
  return Number.isFinite(v) && v > 0 ? v : null;
}

// Mark the draft of a scan as changed when its dpi differs from the dpi of
// the last save or restore. Scans never saved or restored are left alone.
function markDirtyIfDpiChanged(id) {
  const draft = app.drafts.get(id);
  if (!draft || draft.dirty || !app.savedDpi.has(id)) return;
  if (draftDpi(draft) !== app.savedDpi.get(id)) markDirty(draft);
}

// True when a scan has changes that are not saved. A scan opened since the
// page was loaded has a draft that says so. For any other scan the server
// tells, because it keeps changes when the page is reloaded.
function scanUnsaved(s) {
  const draft = app.drafts.get(s.id);
  if (draft) return !!draft.dirty;
  return s.status === "edited";
}

function anyDirty() {
  for (const d of app.drafts.values()) if (d.dirty) return true;
  for (const s of app.scans) if (!app.drafts.has(s.id) && s.status === "edited") return true;
  return false;
}

// Wait for every dpi change still running.
async function waitForDpiUpdates() {
  while (app.dpiUpdates.size) {
    await Promise.all(Array.from(app.dpiUpdates.values()));
  }
}

// ---------- scan list ----------

const STATUS_TEXT = { new: "new", opened: "opened", edited: "edited", saved: "saved" };

function renderScanList() {
  const list = $("scan-list");
  list.textContent = "";
  $("scan-list-empty").hidden = app.scans.length > 0 || app.uploading > 0;
  for (const s of app.scans) {
    let markClass = "mark";
    let markTitle = "not checked yet";
    if (s.doubtful === true) { markClass += " bad"; markTitle = "doubtful"; }
    else if (s.doubtful === false) { markClass += " ok"; markTitle = "looks fine"; }
    let status = STATUS_TEXT[s.status] || s.status;
    if (s.photo_count !== null && s.photo_count !== undefined) {
      status += `, ${s.photo_count} photo${s.photo_count === 1 ? "" : "s"}`;
    }
    // Two scans can have the same name; the photo file names tell them apart.
    if (s.photo_names) status += `, saved as ${s.photo_names}`;
    const unsaved = scanUnsaved(s);
    const li = el(
      "li",
      {
        id: `scan-${s.id}`,
        class: app.cur && app.cur.id === s.id ? "current" : "",
        role: "button",
        tabindex: "0",
        "aria-label": `Open scan ${s.name}`,
        "data-id": s.id,
        onclick: () => openScan(s.id),
        onkeydown: (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openScan(s.id); }
        },
      },
      el("span", { class: markClass, title: markTitle }),
      el("span", { class: "name", title: s.photo_names ? `${s.name}, photos saved as ${s.photo_names}` : s.name }, s.name),
      el("span", { class: unsaved ? "status unsaved" : "status" }, unsaved ? "unsaved fixes" : status)
    );
    list.append(li);
  }
  if (app.uploading > 0) {
    list.append(el("li", { class: "small" }, `Sending ${app.uploading} file${app.uploading === 1 ? "" : "s"}...`));
  }
}

async function refreshState() {
  try {
    const st = await api("GET", "/api/state");
    app.outDir = st.out_dir;
    app.defaultDpi = st.default_dpi;
    app.scans = st.scans || [];
    $("out-dir").textContent = app.outDir;
    renderScanList();
  } catch (err) {
    showMessage(err.message, true);
  }
}

function updateScanEntry(entry) {
  const i = app.scans.findIndex((s) => s.id === entry.id);
  if (i >= 0) app.scans[i] = Object.assign({}, app.scans[i], entry);
  else app.scans.push(entry);
  renderScanList();
}

// ---------- uploads ----------

const OK_EXT = [".jpg", ".jpeg", ".png", ".tif", ".tiff"];

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length || app.stopped) return;
  const errors = [];
  const firstNew = [];
  app.uploading += files.length;
  renderScanList();
  // One file at a time, in the order given, so earlier scans keep their names.
  for (const file of files) {
    const lower = file.name.toLowerCase();
    try {
      if (!OK_EXT.some((ext) => lower.endsWith(ext))) {
        throw new Error("not a JPEG, PNG or TIFF file");
      }
      // The File itself is the body, so the browser sends it from disk.
      const entry = await api("PUT", `/api/scans?name=${encodeURIComponent(file.name)}`, undefined, file);
      updateScanEntry(entry);
      firstNew.push(entry.id);
    } catch (err) {
      errors.push(`${file.name}: ${err.message}`);
    } finally {
      app.uploading -= 1;
      renderScanList();
    }
  }
  if (errors.length) showMessage("Some files were not added:\n" + errors.join("\n"), true);
  else showMessage("");
  resetSaveAll();
  if (!app.cur && firstNew.length) openScan(firstNew[0]);
}

function setupDrop() {
  const zone = $("drop-zone");
  let depth = 0;
  document.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes("Files")) return;
    depth += 1;
    document.body.classList.add("dragging");
  });
  document.addEventListener("dragleave", () => {
    depth = Math.max(0, depth - 1);
    if (depth === 0) document.body.classList.remove("dragging");
  });
  document.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  });
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    document.body.classList.remove("dragging");
    zone.classList.remove("over");
    if (e.dataTransfer && e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
  });
  zone.addEventListener("dragover", () => zone.classList.add("over"));
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  $("file-input").addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    uploadFiles(files);
  });
}

// ---------- opening a scan ----------

async function openScan(id) {
  if (app.stopped) return;
  if (app.cur && app.cur.id === id) {
    // Back to the scan already shown: a scan still being opened is not wanted.
    app.openToken += 1;
    $("loading").hidden = true;
    renderScanList();
    return;
  }
  const token = ++app.openToken;
  app.drag = null;
  setDrawMode(false);
  $("loading").hidden = false;
  $("viewport-empty").hidden = true;
  try {
    const detail = await api("POST", `/api/scans/${encodeURIComponent(id)}/open`, {});
    if (token !== app.openToken) return;
    showScan(detail);
    refreshState();
  } catch (err) {
    if (token === app.openToken) showMessage(`Could not open the scan: ${err.message}`, true);
  } finally {
    if (token === app.openToken) $("loading").hidden = true;
  }
}

function showScan(detail) {
  let draft = app.drafts.get(detail.id);
  if (!draft || !draft.dirty) {
    draft = {
      boxes: (detail.boxes || []).map(copyBox),
      dpi: detail.dpi,
      // The server keeps changes when the page is reloaded and reports
      // them as edited; those are not saved yet.
      dirty: !!detail.edited,
      edited: !!detail.edited || (draft ? draft.edited : false),
      version: draft ? draft.version || 0 : 0,
    };
    app.drafts.set(detail.id, draft);
  }
  // Boxes restored from a fixes file were saved with this dpi.
  if (detail.restored && !app.savedDpi.has(detail.id)) {
    app.savedDpi.set(detail.id, draftDpi({ dpi: detail.dpi }));
  }
  app.cur = { id: detail.id, detail, draft, selected: draft.boxes.length ? 0 : -1 };
  $("save-result").hidden = true;

  const img = $("scan-img");
  img.src = `/api/scans/${encodeURIComponent(detail.id)}/view.jpg`;
  $("stage").hidden = false;
  $("overlay").setAttribute("viewBox", `0 0 ${detail.width} ${detail.height}`);
  $("overlay").setAttribute("preserveAspectRatio", "none");
  app.fitMode = true;
  applyZoom();

  // DPI box, only when the file has no usable resolution. The server has
  // already used --dpi where it fits this scan; a value it refused is not
  // filled in here.
  $("dpi-wrap").hidden = !detail.needs_dpi;
  const dpiValue = draft.dpi ?? detail.dpi;
  $("dpi").value = dpiValue ? String(dpiValue) : "";

  renderScanInfo();
  render();
  renderScanList();
  if (draft.dirty) scheduleCheck(0);
  scheduleCrop(0);
  $("viewport").focus({ preventScroll: true });
}

function renderScanInfo() {
  const cur = app.cur;
  if (!cur) {
    $("scan-info").hidden = true;
    $("box-info").hidden = true;
    return;
  }
  const d = cur.detail;
  $("scan-info").hidden = false;
  $("scan-name").textContent = d.name;

  const notice = $("notice");
  if (d.notice) {
    notice.hidden = false;
    notice.textContent = d.notice;
    notice.classList.toggle("ignored", !d.restored);
  } else {
    notice.hidden = true;
  }

  const sd = $("scan-doubts");
  sd.textContent = "";
  const scanDoubts = d.scan_doubts || [];
  sd.hidden = scanDoubts.length === 0;
  if (scanDoubts.length) sd.append(listBlock("Doubts about this scan:", scanDoubts));

  const lines = [];
  if (d.report_line) lines.push(d.report_line);
  if (d.dpi_note) {
    // Once a dpi is typed for a scan that needs one, say that it is used.
    lines.push(d.needs_dpi && d.dpi ? `${d.dpi_note}, ${d.dpi} dpi is used` : d.dpi_note);
  }
  if (d.photo_names) lines.push(`Photos are saved as ${d.photo_names}, N = 1, 2, ...`);
  $("report-line").textContent = lines.join("\n");

  const list = $("box-list");
  list.textContent = "";
  cur.draft.boxes.forEach((b, i) => {
    list.append(
      el(
        "button",
        {
          type: "button",
          id: `pick-box-${i + 1}`,
          class: `${boxIsBad(b) ? "bad" : "ok"}${i === cur.selected ? " current" : ""}`,
          "aria-label": `Select photo ${i + 1}`,
          onclick: () => selectBox(i),
        },
        String(i + 1)
      )
    );
  });
  if (!cur.draft.boxes.length) list.append(el("span", { class: "small" }, "No photos. Use Draw to add one."));
  renderBoxInfo();
}

function renderBoxInfo() {
  const cur = app.cur;
  const has = cur && cur.selected >= 0 && cur.selected < cur.draft.boxes.length;
  $("box-info").hidden = !has;
  $("delete-box").disabled = !has;
  $("turn-cw").disabled = !has;
  $("turn-ccw").disabled = !has;
  $("turn-180").disabled = !has;
  $("tilt").disabled = !has;
  $("save").disabled = !cur || app.stopped;
  $("use-layout").disabled = !cur || cur.draft.boxes.length < 2 || app.busy || app.stopped;
  $("draw-mode").disabled = !cur || app.stopped;
  if (!has) {
    if (document.activeElement !== $("tilt")) $("tilt").value = "";
    return;
  }
  const b = cur.draft.boxes[cur.selected];
  $("box-title").textContent = `Photo ${cur.selected + 1}`;
  $("box-size").textContent = b.size_in
    ? `${b.size_in[0].toFixed(2)} x ${b.size_in[1].toFixed(2)} in`
    : "unknown (no dpi)";
  $("box-px").textContent = `${Math.round(b.width)} x ${Math.round(b.height)} px`;
  $("box-angle").textContent = `${b.angle >= 0 ? "+" : ""}${b.angle.toFixed(1)} deg`;
  $("box-turn").textContent = b.turn ? `${b.turn} deg clockwise` : "none";
  if (document.activeElement !== $("tilt")) $("tilt").value = b.angle.toFixed(1);

  const w = $("box-warnings");
  w.textContent = "";
  w.hidden = !(b.warnings && b.warnings.length);
  if (!w.hidden) w.append(listBlock("Warnings:", b.warnings));
  const dd = $("box-doubts");
  dd.textContent = "";
  dd.hidden = !(b.doubts && b.doubts.length);
  if (!dd.hidden) dd.append(listBlock("Doubtful:", b.doubts));
}

function selectBox(i) {
  if (!app.cur) return;
  app.cur.selected = i;
  render();
  renderScanInfo();
  scheduleCrop(0);
}

// ---------- zoom ----------

function fitZoom() {
  const d = app.cur && app.cur.detail;
  if (!d) return 1;
  const vp = $("viewport");
  const w = vp.clientWidth - 24, h = vp.clientHeight - 64;
  return Math.max(0.05, Math.min(w / d.view_width, h / d.view_height));
}

function applyZoom() {
  const d = app.cur && app.cur.detail;
  if (!d) return;
  if (app.fitMode) app.zoom = fitZoom();
  const stage = $("stage");
  stage.style.width = `${Math.round(d.view_width * app.zoom)}px`;
  stage.style.height = `${Math.round(d.view_height * app.zoom)}px`;
  render();
}

function zoomBy(factor, clientX, clientY) {
  const d = app.cur && app.cur.detail;
  if (!d) return;
  const vp = $("viewport");
  const vr = vp.getBoundingClientRect();
  const ax = clientX === undefined ? vr.left + vp.clientWidth / 2 : clientX;
  const ay = clientY === undefined ? vr.top + vp.clientHeight / 2 : clientY;
  // The point under the anchor, as a fraction of the stage.
  const sr = $("stage").getBoundingClientRect();
  const fx = (ax - sr.left) / sr.width, fy = (ay - sr.top) / sr.height;
  const minZoom = Math.min(fitZoom(), 1) * 0.5;
  app.zoom = Math.min(MAX_ZOOM, Math.max(minZoom, app.zoom * factor));
  app.fitMode = false;
  applyZoom();
  const nr = $("stage").getBoundingClientRect();
  vp.scrollLeft += nr.left + fx * nr.width - ax;
  vp.scrollTop += nr.top + fy * nr.height - ay;
}

// Scan pixels per screen pixel.
function unit() {
  const d = app.cur.detail;
  return d.width / Math.max(1, d.view_width * app.zoom);
}

// ---------- drawing the boxes ----------

const HANDLES = {
  nw: [-1, -1], n: [0, -1], ne: [1, -1], e: [1, 0],
  se: [1, 1], s: [0, 1], sw: [-1, 1], w: [-1, 0],
};
const HANDLE_CURSOR = { n: 0, ne: 45, e: 90, se: 135, s: 0, sw: 45, w: 90, nw: 135 };

function cursorFor(name, angle) {
  const names = ["ns-resize", "nesw-resize", "ew-resize", "nwse-resize"];
  const deg = (((HANDLE_CURSOR[name] + angle) % 180) + 180) % 180;
  return names[Math.round(deg / 45) % 4];
}

function render() {
  const overlay = $("overlay");
  overlay.textContent = "";
  overlay.classList.toggle("drawing", app.drawMode);
  const cur = app.cur;
  if (!cur) return;
  const u = unit();
  // The selected box is drawn last, so its handles sit above any box that
  // overlaps it and stay reachable with the mouse.
  const order = cur.draft.boxes.map((b, i) => i);
  if (cur.selected >= 0 && cur.selected < order.length) {
    order.splice(cur.selected, 1);
    order.push(cur.selected);
  }
  order.forEach((i) => {
    const b = cur.draft.boxes[i];
    const bad = boxIsBad(b);
    const cls = bad ? "bad" : "ok";
    const g = svg("g", {
      class: `box${i === cur.selected ? " selected" : ""}`,
      "data-box": String(i),
      transform: `translate(${b.center[0]} ${b.center[1]}) rotate(${b.angle})`,
    });
    const hw = b.width / 2, hh = b.height / 2;
    g.append(svg("rect", {
      class: `box-outline ${cls}`,
      x: -hw, y: -hh, width: b.width, height: b.height,
      "vector-effect": "non-scaling-stroke",
      "data-part": "body",
    }));

    // A small triangle inside the edge that becomes the top of the saved photo.
    const t = Math.max(10 * u, Math.min(b.width, b.height) * 0.04);
    const tri = {
      0: [[0, -hh + t * 0.3], [-t, -hh + t * 1.5], [t, -hh + t * 1.5]],
      90: [[-hw + t * 0.3, 0], [-hw + t * 1.5, -t], [-hw + t * 1.5, t]],
      180: [[0, hh - t * 0.3], [-t, hh - t * 1.5], [t, hh - t * 1.5]],
      270: [[hw - t * 0.3, 0], [hw - t * 1.5, -t], [hw - t * 1.5, t]],
    }[b.turn || 0];
    if (tri) {
      const p = svg("polygon", {
        class: `box-label ${cls}`,
        points: tri.map((q) => q.join(",")).join(" "),
        "stroke-width": 1.5 * u,
      });
      p.append(svg("title", {}));
      p.lastChild.textContent = "top of the saved photo";
      g.append(p);
    }

    // Number in the middle, kept upright on screen.
    const size = Math.max(16 * u, Math.min(b.width, b.height) * 0.2);
    const label = svg("text", {
      class: `box-label ${cls}`,
      x: 0, y: 0,
      "font-size": size,
      "stroke-width": size * 0.12,
      "text-anchor": "middle",
      "dominant-baseline": "central",
      transform: `rotate(${-b.angle})`,
    });
    label.textContent = String(i + 1);
    g.append(label);

    if (i === cur.selected && !app.drawMode) {
      const hs = HANDLE_PX * u;
      for (const [name, [sx, sy]] of Object.entries(HANDLES)) {
        const h = svg("rect", {
          class: "handle",
          x: sx * hw - hs / 2, y: sy * hh - hs / 2, width: hs, height: hs,
          "vector-effect": "non-scaling-stroke",
          "data-part": "resize",
          "data-handle": name,
        });
        h.style.cursor = cursorFor(name, b.angle);
        g.append(h);
      }
      const gap = ROTATE_GAP_PX * u;
      g.append(svg("line", {
        class: "handle-line", x1: 0, y1: -hh, x2: 0, y2: -hh - gap,
        "vector-effect": "non-scaling-stroke",
      }));
      const knob = svg("circle", {
        class: "handle rot", cx: 0, cy: -hh - gap, r: hs * 0.75,
        "vector-effect": "non-scaling-stroke",
        "data-part": "rotate",
      });
      knob.append(svg("title", {}));
      knob.lastChild.textContent = "Drag to tilt";
      g.append(knob);
    }
    overlay.append(g);
  });

  if (app.drag && app.drag.kind === "draw" && app.drag.rect) {
    const r = app.drag.rect;
    overlay.append(svg("rect", {
      class: "draft-box", x: r.x, y: r.y, width: r.w, height: r.h,
      "vector-effect": "non-scaling-stroke",
    }));
  }
}

// ---------- mouse editing ----------

function scanPoint(e) {
  const r = $("overlay").getBoundingClientRect();
  const d = app.cur.detail;
  return [((e.clientX - r.left) * d.width) / r.width, ((e.clientY - r.top) * d.height) / r.height];
}

function onPointerDown(e) {
  if (!app.cur || e.button !== 0) return;
  const overlay = $("overlay");
  const p = scanPoint(e);
  $("viewport").focus({ preventScroll: true });

  if (app.drawMode) {
    app.drag = { kind: "draw", start: p, rect: null, moved: false };
    overlay.setPointerCapture(e.pointerId);
    e.preventDefault();
    return;
  }

  const target = e.target;
  const group = target.closest ? target.closest("[data-box]") : null;
  if (!group) {
    if (app.cur.selected !== -1) selectBox(-1);
    return;
  }
  const i = Number(group.getAttribute("data-box"));
  if (i !== app.cur.selected) {
    app.cur.selected = i;
    renderScanInfo();
    scheduleCrop(0);
  }
  const part = target.getAttribute("data-part") || "body";
  const box = app.cur.draft.boxes[i];
  const start = copyBox(box);
  let kind = "move";
  let handle = null;
  let startAngle = 0;
  if (part === "resize") {
    kind = "resize";
    handle = target.getAttribute("data-handle");
  } else if (part === "rotate") {
    kind = "rotate";
    startAngle = Math.atan2(p[0] - box.center[0], -(p[1] - box.center[1]));
  }
  app.drag = { kind, index: i, start, startPoint: p, handle, startAngle, moved: false };
  overlay.setPointerCapture(e.pointerId);
  e.preventDefault();
  render();
}

function onPointerMove(e) {
  const drag = app.drag;
  if (!drag || !app.cur) return;
  const p = scanPoint(e);

  if (drag.kind === "draw") {
    const [x0, y0] = drag.start;
    drag.rect = {
      x: Math.min(x0, p[0]), y: Math.min(y0, p[1]),
      w: Math.abs(p[0] - x0), h: Math.abs(p[1] - y0),
    };
    drag.moved = true;
    render();
    return;
  }

  const boxes = app.cur.draft.boxes;
  const s = drag.start;
  const dx = p[0] - drag.startPoint[0], dy = p[1] - drag.startPoint[1];
  if (!drag.moved && Math.hypot(dx, dy) < 2 * unit()) return;
  drag.moved = true;
  const b = copyBox(s);

  if (drag.kind === "move") {
    b.center = [s.center[0] + dx, s.center[1] + dy];
  } else if (drag.kind === "rotate") {
    const now = Math.atan2(p[0] - s.center[0], -(p[1] - s.center[1]));
    let delta = ((now - drag.startAngle) * 180) / Math.PI;
    if (e.shiftKey) delta = Math.round(delta);
    b.angle = s.angle + delta;
    normalizeBox(b);
  } else if (drag.kind === "resize") {
    const [lx, ly] = toLocal(s, dx, dy);
    const [hx, hy] = HANDLES[drag.handle];
    const minSide = MIN_BOX_PX * unit();
    let left = -s.width / 2, right = s.width / 2, top = -s.height / 2, bottom = s.height / 2;
    if (hx < 0) left = Math.min(left + lx, right - minSide);
    if (hx > 0) right = Math.max(right + lx, left + minSide);
    if (hy < 0) top = Math.min(top + ly, bottom - minSide);
    if (hy > 0) bottom = Math.max(bottom + ly, top + minSide);
    const [wx, wy] = toWorld(s, (left + right) / 2, (top + bottom) / 2);
    b.center = [s.center[0] + wx, s.center[1] + wy];
    b.width = right - left;
    b.height = bottom - top;
  }
  boxes[drag.index] = b;
  render();
  renderBoxInfo();
}

function onPointerUp() {
  const drag = app.drag;
  app.drag = null;
  if (!drag || !app.cur) return;
  if (drag.kind === "draw") {
    const r = drag.rect;
    const min = MIN_BOX_PX * unit();
    if (r && r.w >= min && r.h >= min) {
      app.cur.draft.boxes.push({
        center: [r.x + r.w / 2, r.y + r.h / 2],
        width: r.w, height: r.h, angle: 0, turn: 0,
        warnings: [], doubts: [], size_in: null,
      });
      app.cur.selected = app.cur.draft.boxes.length - 1;
      setDrawMode(false);
      changed(0);
    } else {
      render();
    }
    return;
  }
  if (drag.moved) changed(0);
  else render();
}

// Call after any change to the boxes.
function changed(delay) {
  const cur = app.cur;
  if (!cur) return;
  markDirty(cur.draft);
  cur.draft.edited = true;
  // The last save result no longer matches the boxes.
  $("save-result").hidden = true;
  render();
  renderScanInfo();
  renderScanList();
  scheduleCheck(delay);
  scheduleCrop(delay);
}

function setDrawMode(on) {
  app.drawMode = !!on && !!app.cur;
  $("draw-mode").setAttribute("aria-pressed", app.drawMode ? "true" : "false");
  if (app.cur) render();
}

// ---------- box actions ----------

function selectedBox() {
  const cur = app.cur;
  if (!cur || cur.selected < 0 || cur.selected >= cur.draft.boxes.length) return null;
  return cur.draft.boxes[cur.selected];
}

function deleteSelected() {
  const cur = app.cur;
  if (!selectedBox()) return;
  cur.draft.boxes.splice(cur.selected, 1);
  cur.selected = Math.min(cur.selected, cur.draft.boxes.length - 1);
  changed(0);
}

function turnSelected(deg) {
  const b = selectedBox();
  if (!b) return;
  b.turn = (((b.turn || 0) + deg) % 360 + 360) % 360;
  changed(0);
}

function tiltSelected(delta) {
  const b = selectedBox();
  if (!b) return;
  b.angle = round(b.angle + delta, 3);
  normalizeBox(b);
  changed(300);
}

function setTilt(value) {
  const b = selectedBox();
  if (!b) return;
  const v = Number(value);
  if (!Number.isFinite(v)) {
    renderBoxInfo();
    return;
  }
  b.angle = round(Math.max(-45, Math.min(45, v)), 3);
  changed(0);
}

function moveSelected(dx, dy) {
  const b = selectedBox();
  if (!b) return;
  b.center = [b.center[0] + dx, b.center[1] + dy];
  changed(300);
}

// ---------- checks and crop picture ----------

function currentDpi() {
  const cur = app.cur;
  if (!cur) return null;
  return draftDpi(cur.draft);
}

function scheduleCheck(delay) {
  clearTimeout(app.checkTimer);
  app.checkTimer = setTimeout(runCheck, delay || 0);
}

async function runCheck() {
  const cur = app.cur;
  if (!cur || app.stopped) return;
  const seq = ++app.checkSeq;
  const id = cur.id;
  const boxes = cur.draft.boxes;
  try {
    const res = await api("POST", `/api/scans/${encodeURIComponent(id)}/check`, {
      boxes: boxes.map(apiBox),
      dpi: currentDpi(),
    });
    if (seq !== app.checkSeq || !app.cur || app.cur.id !== id) return;
    const now = app.cur.draft.boxes;
    if (res.boxes && res.boxes.length === now.length) {
      res.boxes.forEach((r, i) => {
        now[i].size_in = r.size_in ?? null;
        now[i].warnings = r.warnings || [];
        now[i].doubts = r.doubts || [];
      });
    }
    if (Array.isArray(res.scan_doubts)) app.cur.detail.scan_doubts = res.scan_doubts;
    if (typeof res.report_line === "string") app.cur.detail.report_line = res.report_line;
    render();
    renderScanInfo();
    clearMessage("check");
  } catch (err) {
    if (seq === app.checkSeq) showMessage(`Check failed: ${err.message}`, true, "check");
  }
}

function scheduleCrop(delay) {
  clearTimeout(app.cropTimer);
  app.cropTimer = setTimeout(runCrop, delay || 0);
}

async function runCrop() {
  const img = $("crop-img");
  const b = selectedBox();
  const seq = ++app.cropSeq;
  if (!b || app.stopped) {
    img.hidden = true;
    $("crop-wait").hidden = true;
    return;
  }
  const id = app.cur.id;
  $("crop-wait").hidden = false;
  try {
    const blob = await api("POST", `/api/scans/${encodeURIComponent(id)}/crop-preview`, {
      box: apiBox(b),
      dpi: currentDpi(),
    });
    if (seq !== app.cropSeq) return;
    if (app.cropUrl) URL.revokeObjectURL(app.cropUrl);
    app.cropUrl = URL.createObjectURL(blob);
    img.src = app.cropUrl;
    img.hidden = false;
    clearMessage("crop");
  } catch (err) {
    if (seq === app.cropSeq) {
      img.hidden = true;
      showMessage(`Could not make the photo picture: ${err.message}`, true, "crop");
    }
  } finally {
    if (seq === app.cropSeq) $("crop-wait").hidden = true;
  }
}

// ---------- dpi ----------

// Read the dpi box. An empty box means no dpi: sizes are then not checked.
// Returns {ok: false} when the text is not a dpi.
function readDpiBox() {
  const text = $("dpi").value.trim();
  const v = text === "" ? null : Number(text);
  if (v !== null && (!Number.isFinite(v) || v <= 0)) return { ok: false, value: null };
  return { ok: true, value: v };
}

// True when the dpi box of the open scan shows something other than the
// dpi of its draft, for example when the box was typed in and its change
// event has not fired yet.
function dpiBoxDiffers(draft) {
  if ($("dpi-wrap").hidden) return false;
  const read = readDpiBox();
  return !read.ok || draftDpi({ dpi: read.value }) !== draftDpi(draft);
}

const BAD_DPI = "DPI must be a number above 0, or empty.";

// Start a dpi change for the open scan. Returns a promise that resolves to
// null when the change worked, or to the error text shown when it did not.
// The promise is kept in app.dpiUpdates until it is done, and a second
// change of the same scan waits for the first.
function onDpiChange() {
  const cur = app.cur;
  if (!cur) return Promise.resolve(null);
  const read = readDpiBox();
  if (!read.ok) {
    showMessage(BAD_DPI, true);
    return Promise.resolve(BAD_DPI);
  }
  showMessage("");
  const id = cur.id;
  const v = read.value;
  cur.draft.dpi = v;
  const before = app.dpiUpdates.get(id) || Promise.resolve(null);
  const p = before.then(() => applyDpi(id, v));
  app.dpiUpdates.set(id, p);
  p.then(() => { if (app.dpiUpdates.get(id) === p) app.dpiUpdates.delete(id); });
  return p;
}

async function applyDpi(id, v) {
  const cur = app.cur;
  if (!cur || cur.id !== id) {
    // Another scan was opened while an earlier dpi change ran. Keep the
    // dpi in the draft; it is sent with the next check or save.
    const d = app.drafts.get(id);
    if (d) {
      d.dpi = v;
      markDirty(d);
      renderScanList();
    }
    return null;
  }
  // An earlier dpi change may have put a new draft in place.
  cur.draft.dpi = v;
  if (!cur.draft.edited && !cur.detail.edited) {
    // No fixes yet, so find the photos again with the new dpi.
    const draft = cur.draft;
    const version = draft.version || 0;
    $("loading").hidden = false;
    try {
      const detail = await api("POST", `/api/scans/${encodeURIComponent(id)}/dpi`, { dpi: v });
      if (!app.cur || app.cur.id !== id) return null;
      if ((draft.version || 0) !== version) {
        // The user changed boxes while the photos were found again. Keep
        // those changes and only take the new dpi and checks.
        app.cur.detail = Object.assign({}, detail, { boxes: app.cur.detail.boxes });
        markDirtyIfDpiChanged(id);
        renderScanInfo();
        scheduleCheck(0);
        scheduleCrop(0);
      } else {
        app.drafts.delete(id);
        const keepZoom = { zoom: app.zoom, fit: app.fitMode };
        showScan(detail);
        app.zoom = keepZoom.zoom;
        app.fitMode = keepZoom.fit;
        applyZoom();
        app.drafts.get(id).dpi = v;
        // A dpi that differs from the saved one must still be saved.
        markDirtyIfDpiChanged(id);
        renderScanList();
      }
      refreshState();
      return null;
    } catch (err) {
      const text = `Could not change the dpi: ${err.message}`;
      showMessage(text, true);
      return text;
    } finally {
      $("loading").hidden = true;
    }
  }
  markDirty(cur.draft);
  renderScanList();
  scheduleCheck(0);
  scheduleCrop(0);
  return null;
}

// ---------- saving ----------

function fileList(title, names) {
  if (!names || !names.length) return el("p", { class: "small" }, `${title}: none`);
  return listBlock(`${title}:`, names);
}

async function saveCurrent() {
  const cur = app.cur;
  if (!cur || app.busy) return;
  const id = cur.id;
  const name = cur.detail.name;
  app.busy = true;
  $("save").disabled = true;
  try {
    // A dpi typed in the box but not taken yet is taken first. Then wait for
    // every dpi change of this scan, since it may find the photos again and
    // replace the boxes.
    let dpiError = null;
    if (dpiBoxDiffers(cur.draft)) dpiError = await onDpiChange();
    while (!dpiError && app.dpiUpdates.has(id)) dpiError = await app.dpiUpdates.get(id);
    if (dpiError) {
      showMessage(`${dpiError}\nThe scan was not saved.`, true);
      return;
    }
    const sentDraft = app.drafts.get(id);
    if (!sentDraft || app.stopped) return;
    const sentVersion = sentDraft.version || 0;
    const sentDpi = draftDpi(sentDraft);
    const res = await api("POST", `/api/scans/${encodeURIComponent(id)}/save`, {
      boxes: sentDraft.boxes.map(apiBox),
      dpi: sentDpi,
    });
    app.savedDpi.set(id, sentDpi);
    // Changes made while the save ran are not in the saved files.
    const draft = app.drafts.get(id);
    if (draft && draft === sentDraft && (draft.version || 0) === sentVersion) draft.dirty = false;
    // The dpi box may have been changed while the save ran.
    markDirtyIfDpiChanged(id);
    const box = $("save-result");
    box.textContent = "";
    box.append(el("h3", null, `Saved ${name}`));
    if (res.report_line) box.append(el("p", { class: "small" }, res.report_line));
    box.append(fileList("Written", res.written));
    box.append(fileList("Deleted", res.deleted));
    box.hidden = !(app.cur && app.cur.id === id);
    showMessage("");
    resetSaveAll();
    await refreshState();
  } catch (err) {
    showMessage(`Save failed: ${err.message}`, true);
  } finally {
    app.busy = false;
    renderBoxInfo();
  }
}

function resetSaveAll() {
  app.saveAllForce = false;
  const b = $("save-all");
  b.textContent = "Save all";
  b.classList.remove("force");
  b.setAttribute("aria-label", "Save all clean scans");
}

async function confirmLayout() {
  const cur = app.cur;
  if (!cur || app.busy || app.stopped) return;
  app.busy = true;
  try {
    await waitForDpiUpdates();
    const res = await api("POST", `/api/scans/${encodeURIComponent(cur.id)}/layout`, {
      boxes: cur.draft.boxes.map(apiBox),
    });
    showMessage(`Saved a layout with ${res.slots} positions for subsequent scans.`);
  } catch (err) {
    showMessage(`Could not save the layout: ${err.message}`, true);
  } finally {
    app.busy = false;
    renderBoxInfo();
  }
}

async function saveAll() {
  if (app.busy || app.stopped) return;
  const force = app.saveAllForce;
  app.busy = true;
  $("save-all").disabled = true;
  showMessage(force ? "Saving all scans, including doubtful ones..." : "Saving all scans...");
  try {
    await waitForDpiUpdates();
    const edited = app.scans.filter(scanUnsaved).map((s) => s.id);
    if (app.cur && dpiBoxDiffers(app.cur.draft)) edited.push(app.cur.id);
    const res = await api("POST", "/api/save-all", { force, edited });
    const box = $("save-all-result");
    box.textContent = "";
    const saved = res.saved || [];
    const skipped = res.skipped_doubtful || [];
    const errors = res.errors || [];
    if (saved.length) {
      box.append(listBlock(
        `Saved ${saved.length} scan${saved.length === 1 ? "" : "s"}:`,
        saved.map((s) => {
          const w = (s.written || []).length, d = (s.deleted || []).length;
          let text = `${s.name}: ${w} file${w === 1 ? "" : "s"} written`;
          if (d) text += `, ${d} deleted (${s.deleted.join(", ")})`;
          return text;
        })
      ));
    } else {
      box.append(el("p", null, "No new scans to save."));
    }
    if (skipped.length) {
      box.append(listBlock("Not saved because the result is doubtful:", skipped, "doubts"));
      if (!force) box.append(el("p", null, "Open them to check, or click \"Save all, including doubtful\"."));
    }
    if (errors.length) {
      box.append(listBlock("Errors:", errors.map((x) => (
        typeof x === "string" ? x : `${x.name || ""}${x.name ? ": " : ""}${x.error || JSON.stringify(x)}`
      )), "doubts"));
    }
    if (res.skipped_edited && res.skipped_edited.length) {
      box.append(listBlock("Edited scans — use Save after checking the changes:", res.skipped_edited));
    }
    box.append(el("button", { type: "button", id: "close-save-all", onclick: () => { box.hidden = true; } }, "Close"));
    box.hidden = false;
    showMessage("");
    resetSaveAll();
    if (skipped.length && !force) {
      app.saveAllForce = true;
      const b = $("save-all");
      b.textContent = "Save all, including doubtful";
      b.classList.add("force");
      b.setAttribute("aria-label", "Save all, including doubtful scans");
    }
    await refreshState();
  } catch (err) {
    showMessage(`Save all failed: ${err.message}`, true);
  } finally {
    app.busy = false;
    $("save-all").disabled = false;
  }
}

async function quit() {
  if (app.stopped) return;
  // A dpi change still running may change what is unsaved.
  await waitForDpiUpdates();
  if (anyDirty() && !window.confirm("Some fixes are not saved. Quit anyway?")) return;
  if (app.busy && !window.confirm(
    "A save is still running. photosplit stops when it is finished, and Save all " +
    "stops after the scan it is saving. Quit anyway?")) return;
  try {
    await api("POST", "/api/quit", {});
  } catch (err) {
    // The server may stop before it answers; treat that as stopped.
  }
  app.stopped = true;
  $("stopped").hidden = false;
  renderBoxInfo();
}

// ---------- keys ----------

function onKeyDown(e) {
  const t = e.target;
  // Alt+Left and Alt+Right tilt the selected box. They are always kept
  // from the browser, which would otherwise go back or forward a page.
  if (e.altKey && !e.ctrlKey && !e.metaKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
    e.preventDefault();
    if (app.stopped || !app.cur) return;
    const inTilt = t && t.id === "tilt";
    if (inTilt && selectedBox()) setTilt(t.value);
    tiltSelected(e.key === "ArrowLeft" ? -0.1 : 0.1);
    if (inTilt && selectedBox()) t.value = selectedBox().angle.toFixed(1);
    return;
  }
  if (app.stopped || !app.cur) return;
  if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
  if (t && t.tagName === "BUTTON" && (e.key === " " || e.key === "Enter")) return;

  if (e.key === "Escape") {
    if (app.drawMode) setDrawMode(false);
    else selectBox(-1);
    e.preventDefault();
    return;
  }
  if (!selectedBox()) return;
  if (e.key === "Delete" || e.key === "Backspace") {
    deleteSelected();
    e.preventDefault();
    return;
  }
  const step = e.shiftKey ? 10 : 1;
  if (e.altKey) return;
  if (e.ctrlKey || e.metaKey) return;
  const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
  if (moves[e.key]) {
    moveSelected(...moves[e.key]);
    e.preventDefault();
  }
}

// ---------- start ----------

function setup() {
  setupDrop();
  const overlay = $("overlay");
  overlay.addEventListener("pointerdown", onPointerDown);
  overlay.addEventListener("pointermove", onPointerMove);
  overlay.addEventListener("pointerup", onPointerUp);
  overlay.addEventListener("pointercancel", onPointerUp);
  $("scan-img").addEventListener("dragstart", (e) => e.preventDefault());

  $("viewport").addEventListener("wheel", (e) => {
    if (!e.ctrlKey || !app.cur) return;
    e.preventDefault();
    zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY);
  }, { passive: false });

  $("zoom-in").addEventListener("click", () => zoomBy(1.25));
  $("zoom-out").addEventListener("click", () => zoomBy(1 / 1.25));
  $("zoom-fit").addEventListener("click", () => { app.fitMode = true; applyZoom(); });
  $("draw-mode").addEventListener("click", () => setDrawMode(!app.drawMode));
  $("delete-box").addEventListener("click", deleteSelected);
  $("turn-cw").addEventListener("click", () => turnSelected(90));
  $("turn-ccw").addEventListener("click", () => turnSelected(-90));
  $("turn-180").addEventListener("click", () => turnSelected(180));
  $("tilt").addEventListener("change", (e) => setTilt(e.target.value));
  $("tilt").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); setTilt(e.target.value); }
  });
  $("dpi").addEventListener("change", onDpiChange);
  $("save").addEventListener("click", saveCurrent);
  $("use-layout").addEventListener("click", confirmLayout);
  $("save-all").addEventListener("click", saveAll);
  $("quit").addEventListener("click", quit);
  document.addEventListener("keydown", onKeyDown);

  // Panels above the scan (messages, the Save all result) change the space
  // the scan has, so watch the viewport itself, not only the window.
  new ResizeObserver(() => { if (app.fitMode) applyZoom(); }).observe($("viewport"));
  window.addEventListener("beforeunload", (e) => {
    if (!app.stopped && (anyDirty() || app.dpiUpdates.size > 0)) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  $("stage").hidden = true;
  renderBoxInfo();
  refreshState();
}

document.addEventListener("DOMContentLoaded", setup);
