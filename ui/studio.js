const el = (id) => document.getElementById(id);
const state = { samples: new Map(), fields: new Map(), source: null, file: null, imageUrl: null, printUrl: null };

async function checked(response) {
  if (response.ok) return response;
  const error = await response.json().catch(() => ({}));
  if (typeof error.detail === "string") throw new Error(error.detail);
  const text = error.detail && !Array.isArray(error.detail) ? Object.values(error.detail).join(" ") : "";
  throw new Error(text || "The request could not be completed.");
}

function error(text) {
  el("error").textContent = text;
  el("error").hidden = !text;
}

function showScan(src, name, layout) {
  el("scan").src = src;
  el("scan").alt = name;
  el("scan").hidden = false;
  const slab = layout === "slab";
  el("scan-holder").classList.toggle("wide", layout === "label");
  el("region").hidden = !slab;
  el("zone").hidden = !slab;
  el("source-type").textContent = slab ? "SLAB SCAN" : layout === "label" ? "LABEL CROP" : "IMAGE UPLOAD";
}

function clearFields() {
  for (const field of state.fields.values()) {
    field.input.value = "";
    field.status.textContent = "";
    field.status.className = "confidence";
    field.detail.hidden = true;
  }
  el("preview").disabled = true;
  el("metadata").disabled = true;
  el("summary").textContent = "Waiting for extraction";
  error("");
}

function selectSample(sample) {
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = null;
  state.source = sample;
  state.file = null;
  el("upload").value = "";
  el("filename").hidden = true;
  el("samples").value = sample.id;
  showScan(sample.source, sample.title + " specimen slab", "slab");
  el("source-message").textContent = "";
  clearFields();
}

function renderExtraction(result) {
  for (const [key, info] of Object.entries(result.fields)) {
    const field = state.fields.get(key);
    field.input.value = info.value || "";
    field.status.textContent = info.needs_review ? "Review" : Math.round(info.confidence) + "%";
    field.status.className = "confidence" + (info.needs_review ? " review" : "");
    field.status.title = info.source + (info.confidence == null ? "" : " confidence " + info.confidence + "%");
    const evidence = info.text ? "Read: " + info.text : "Enter the value from the scan.";
    field.detail.textContent = info.needs_review ? evidence + (info.alternative ? " · TrOCR: " + info.alternative : "") : "";
    field.detail.hidden = !info.needs_review;
  }
  updateSummary();
  el("preview").disabled = false;
  el("metadata").disabled = false;
}

function updateSummary() {
  const fields = [...state.fields.values()];
  const review = fields.filter((field) => field.status.classList.contains("review") || !field.input.value.trim()).length;
  const edited = fields.some((field) => field.status.classList.contains("edited"));
  el("summary").textContent = review ? review + " to review" : fields.length + (edited ? " fields ready" : " fields read");
}

async function extract() {
  if (!state.source || el("extract").disabled) return;
  clearFields();
  const body = new FormData();
  body.set("layout", el("layout").value);
  if (state.file) body.set("image", state.file);
  else body.set("sample_id", state.source.id);
  for (const name of ["extract", "layout", "upload", "samples"]) el(name).disabled = true;
  el("source-message").textContent = "Reading the label…";
  try {
    const response = await checked(await fetch("/api/extract", { method: "POST", body }));
    const result = await response.json();
    showScan(state.source.source, el("scan").alt, result.layout);
    renderExtraction(result);
    el("source-message").textContent = "Extraction complete";
  } catch (exception) {
    error(exception.message);
    el("source-message").textContent = "";
  } finally {
    for (const name of ["extract", "layout", "upload", "samples"]) el(name).disabled = false;
  }
}

function fieldValues() {
  return Object.fromEntries([...state.fields].map(([key, field]) => [key, field.input.value.trim()]));
}

async function output(kind, inline = false) {
  const response = await checked(await fetch("/api/export/" + kind + (inline ? "?inline=true" : ""), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fields: fieldValues() }),
  }));
  return response.blob();
}

async function download(kind) {
  if (!el("print-form").reportValidity()) return;
  try {
    const url = URL.createObjectURL(await output(kind));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "card-label." + kind;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (exception) {
    el("print-dialog").close();
    error(exception.message);
  }
}

el("source-form").addEventListener("submit", (event) => { event.preventDefault(); extract(); });
el("samples").addEventListener("change", () => selectSample(state.samples.get(el("samples").value)));
el("upload").addEventListener("change", () => {
  const file = el("upload").files[0];
  if (!file) return;
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = URL.createObjectURL(file);
  state.source = { source: state.imageUrl, title: file.name };
  state.file = file;
  el("samples").value = "";
  el("filename").textContent = file.name;
  el("filename").hidden = false;
  el("source-message").textContent = "";
  showScan(state.imageUrl, file.name, el("layout").value);
  clearFields();
});
el("layout").addEventListener("change", () => {
  if (!state.file) return;
  showScan(state.source.source, state.source.title, el("layout").value);
  el("source-message").textContent = "";
  clearFields();
});
el("metadata").addEventListener("click", () => download("json"));
el("download-csv").addEventListener("click", () => download("csv"));
el("download-png").addEventListener("click", () => download("png"));
el("print-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  error("");
  el("preview").disabled = true;
  try {
    if (state.printUrl) URL.revokeObjectURL(state.printUrl);
    state.printUrl = URL.createObjectURL(await output("png", true));
    el("print-image").src = state.printUrl;
    el("print-dialog").showModal();
  } catch (exception) {
    error(exception.message);
  } finally {
    el("preview").disabled = false;
  }
});

async function boot() {
  el("extract").disabled = true;
  try {
    const details = await (await checked(await fetch("/api/studio"))).json();
    el("engine").textContent = details.engine;
    el("engine").hidden = false;
    for (const { key, label } of details.fields) {
      const item = el("field-template").content.firstElementChild.cloneNode(true);
      const labelElement = item.querySelector("label");
      const input = item.querySelector("input");
      const status = item.querySelector(".confidence");
      const detail = item.querySelector(".field-detail");
      input.id = "field-" + key;
      labelElement.htmlFor = input.id;
      labelElement.textContent = label;
      input.addEventListener("input", () => {
        status.textContent = "Edited";
        status.className = "confidence edited";
        detail.hidden = true;
        updateSummary();
        error("");
      });
      state.fields.set(key, { input, status, detail });
      el("fields").append(item);
    }
    for (const sample of details.samples) {
      state.samples.set(sample.id, sample);
      el("samples").append(new Option(sample.title, sample.id));
    }
    selectSample(details.samples[0]);
    el("extract").disabled = false;
    extract();
  } catch (exception) {
    error(exception.message);
  }
}

boot();
