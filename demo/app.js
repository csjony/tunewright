// The Tunewright demo: the model CI just trained, exported to ONNX and run in
// the browser with ONNX Runtime Web, plus the test split's numbers.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const nice = (label) => label.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
const COLORS = ["#6ea8ff", "#4fd18b", "#ffc65c", "#c792ea", "#ff8a65", "#8bd5ff"];

// Text cleaning, exactly as tunewright/text.py does it before training and serving.
const CLEAN_RULES = [
  [/<[^>]{0,200}>/g, " "],
  [/https?:\/\/\S+/g, " <url> "],
  [/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, " <email> "],
  [/\+?\d[\d ()-]{7,}\d/g, " <phone> "],
  [/\s+/g, " "],
];
function ticketText(subject, body) {
  let text = `${subject || ""} . ${body || ""}`.toLowerCase();
  for (const [re, to] of CLEAN_RULES) text = text.replace(re, to);
  return text.trim().replace(/^[ .]+|[ .]+$/g, "");
}

// The tokenizer: BERT's normalizer and pre-tokenizer, then a word-level vocabulary.
const isPunct = (c) => /[!-\/:-@\[-`{-~]/.test(c) || /\p{P}/u.test(c);
const isCjk = (c) => /[\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]|[\u{20000}-\u{2FA1F}]/u.test(c);
function words(text) {
  let s = "";
  for (const c of text) {
    const cp = c.codePointAt(0);
    if (cp === 0 || cp === 0xfffd || (/\p{C}/u.test(c) && !/[\t\n\r]/.test(c))) continue;
    s += /\s/.test(c) ? " " : isCjk(c) ? ` ${c} ` : c;
  }
  s = s.normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase();
  const out = [];
  for (const chunk of s.split(/\s+/)) {
    let cur = "";
    for (const c of chunk) {
      if (isPunct(c)) {
        if (cur) out.push(cur);
        out.push(c);
        cur = "";
      } else cur += c;
    }
    if (cur) out.push(cur);
  }
  return out;
}

let session, meta, vocab, data;
const index = new Map();

function encode(tokens) {
  const ids = tokens.slice(0, meta.max_length - 2).map((w) => index.get(w) ?? meta.special.unk);
  return [meta.special.cls, ...ids, meta.special.sep];
}

async function logits(batch) {
  const len = Math.max(...batch.map((b) => b.length));
  const n = batch.length;
  const ids = new BigInt64Array(n * len);
  const mask = new BigInt64Array(n * len);
  batch.forEach((b, i) => b.forEach((id, j) => { ids[i * len + j] = BigInt(id); mask[i * len + j] = 1n; }));
  for (let i = 0; i < n; i++) for (let j = batch[i].length; j < len; j++) ids[i * len + j] = BigInt(meta.special.pad);
  const out = await session.run({
    input_ids: new ort.Tensor("int64", ids, [n, len]),
    attention_mask: new ort.Tensor("int64", mask, [n, len]),
  });
  const flat = out.logits.data;
  const k = meta.labels.length;
  return Array.from({ length: n }, (_, i) => softmax(Array.from(flat.slice(i * k, i * k + k))));
}
const softmax = (xs) => { const m = Math.max(...xs); const e = xs.map((x) => Math.exp(x - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); };

async function classify(subject, body) {
  const tokens = words(ticketText(subject, body));
  const ids = encode(tokens);
  // Leave each word out in turn: how much does the winning category's score drop?
  const variants = tokens.slice(0, meta.max_length - 2).map((_, i) => ids.filter((_, j) => j !== i + 1));
  const [probs, ...without] = await logits([ids, ...variants]);
  const best = probs.indexOf(Math.max(...probs));
  const weight = without.map((p) => probs[best] - p[best]);
  return { tokens, ids, probs, best, weight };
}

let pending = 0;
async function update() {
  const ticket = ++pending;
  const subject = $("subject").value;
  const body = $("body").value;
  if (!(subject + body).trim()) { $("answer").hidden = true; $("status").textContent = "Write a ticket to see where it goes."; $("status").hidden = false; return; }
  const r = await classify(subject, body);
  if (ticket !== pending) return;
  $("status").hidden = true;
  $("answer").hidden = false;
  const conf = r.probs[r.best];
  const review = conf < meta.review_below;
  $("label").textContent = nice(meta.labels[r.best]);
  $("badge").textContent = review ? `Needs a person · ${pct(conf)} sure` : `Routed · ${pct(conf)} sure`;
  $("badge").className = `badge ${review ? "warn" : "ok"}`;
  const order = r.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  $("scores").innerHTML = order.map(([p, i]) =>
    `<div class="score${i === r.best ? " best" : ""}"><span>${esc(nice(meta.labels[i]))}</span><div class="bar"><i style="width:${(100 * p).toFixed(1)}%;background:${COLORS[i % COLORS.length]}"></i></div><b>${pct(p, 1)}</b></div>`).join("");
  const top = Math.max(1e-6, ...r.weight.map(Math.abs));
  $("words").innerHTML = r.tokens.map((w, i) => {
    const known = index.has(w);
    const wt = r.weight[i] ?? 0;
    const a = Math.max(0, wt) / top;
    const title = known ? (wt >= 0 ? `+${pct(wt, 1)} for ${nice(meta.labels[r.best])}` : `${pct(wt, 1)} (points elsewhere)`) : "not in the model's vocabulary";
    return `<span class="w${known ? "" : " unk"}" style="--a:${a.toFixed(3)}" title="${esc(title)}">${esc(w)}</span>`;
  }).join(" ");
  const unknown = r.tokens.filter((w) => !index.has(w)).length;
  $("explain").textContent = `Darker words pushed it hardest toward ${nice(meta.labels[r.best])} (each word left out in turn, ${r.tokens.length + 1} model runs).` +
    (unknown ? ` ${unknown} dotted ${unknown === 1 ? "word is" : "words are"} new to the model, which learned its words from a small sample export.` : "");
}

function examples() {
  $("examples").innerHTML = data.examples.map((t, i) => `<button type="button" data-i="${i}">${esc(t.subject)}</button>`).join("");
  $("examples").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const t = data.examples[Number(b.dataset.i)];
    $("subject").value = t.subject;
    $("body").value = t.body;
    update();
  });
}

// The browser model must answer the same as the API container did.
async function parity() {
  let same = 0, worst = 0;
  for (const t of data.examples) {
    const r = await classify(t.subject, t.body);
    const label = meta.labels[r.best];
    if (label === t.api.category) same++;
    worst = Math.max(worst, Math.abs(r.probs[r.best] - t.api.confidence));
  }
  const ok = same === data.examples.length && worst < 0.002;
  $("parity").innerHTML = ok
    ? `Checked on load: the browser model gives the same answer as the API container for all ${same} example tickets (confidence within ${(worst * 100).toFixed(2)} points). Model file: ${(meta.bytes / 1024).toFixed(0)} KB, exported with ONNX opset ${meta.opset}.`
    : `<span class="err">The browser model disagrees with the API on ${data.examples.length - same} of ${data.examples.length} example tickets.</span>`;
  document.body.dataset.parity = ok ? "ok" : "mismatch";
}

// Quality: per-class precision, recall, F1 and the confusion matrix, from the test split.
function quality() {
  const labels = meta.labels;
  const n = labels.length;
  const m = Array.from({ length: n }, () => new Array(n).fill(0));
  const at = Object.fromEntries(labels.map((l, i) => [l, i]));
  for (const t of data.test) m[at[t.label]][at[t.predicted]]++;
  const total = data.test.length;
  const correct = labels.reduce((s, _, i) => s + m[i][i], 0);
  const rows = labels.map((l, i) => {
    const tp = m[i][i];
    const support = m[i].reduce((a, b) => a + b, 0);
    const predicted = m.reduce((s, row) => s + row[i], 0);
    const p = predicted ? tp / predicted : 0;
    const r = support ? tp / support : 0;
    return { l, p, r, f: p + r ? (2 * p * r) / (p + r) : 0, support };
  });
  const ev = data.eval;
  $("metrics").innerHTML = [
    [ev.macro_f1.toFixed(3), `macro-F1 (gate ${ev.min_macro_f1})`, ev.passed ? "ok" : "bad"],
    [pct(correct / total, 1), "accuracy"],
    [total.toLocaleString(), "test tickets"],
    [data.etl.input_rows.toLocaleString(), "rows in the raw export"],
    [pct(data.train.trainable_share, 1), "of weights trained (LoRA)"],
  ].map(([b, s, c]) => `<div class="stat ${c || ""}"><b>${esc(b)}</b><span>${esc(s)}</span></div>`).join("");

  const bar = (x) => `<div class="mini"><i style="width:${(100 * x).toFixed(1)}%"></i></div><span>${x.toFixed(2)}</span>`;
  if (ev.macro_f1 >= 0.99) {
    $("metrics").insertAdjacentHTML("afterend", `<p class="muted small" style="margin-top:10px">The made-up sample export is built from ticket templates, so its test split is easy for the model. The example tickets at the top, written in new words, are the harder test, and the model misreads some of them.</p>`);
  }
  $("classes").innerHTML = `<tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th></tr>` +
    rows.map((r) => `<tr><td>${esc(nice(r.l))}</td><td>${bar(r.p)}</td><td>${bar(r.r)}</td><td>${bar(r.f)}</td><td>${r.support}</td></tr>`).join("");

  const max = Math.max(...m.flat());
  let html = `<table class="matrix"><tr><th class="corner">actual ↓ predicted →</th>${labels.map((l) => `<th>${esc(nice(l))}</th>`).join("")}</tr>`;
  m.forEach((row, i) => {
    html += `<tr><th>${esc(nice(labels[i]))}</th>` + row.map((v, j) => {
      const a = v / max;
      const cls = i === j ? "hit" : v ? "miss" : "zero";
      return `<td class="${cls}" style="--a:${a.toFixed(3)}" data-a="${i}" data-p="${j}" tabindex="${v ? 0 : -1}" title="${v} ${nice(labels[i])} tickets predicted as ${nice(labels[j])}">${v}</td>`;
    }).join("") + "</tr>";
  });
  $("confusion").innerHTML = html + "</table>";
  const open = (td) => {
    const a = labels[Number(td.dataset.a)], p = labels[Number(td.dataset.p)];
    const list = data.test.filter((t) => t.label === a && t.predicted === p).sort((x, y) => y.confidence - x.confidence);
    $("cell").hidden = false;
    $("cell").innerHTML = `<h3>${list.length} ${esc(nice(a))} ${list.length === 1 ? "ticket" : "tickets"} predicted as ${esc(nice(p))}</h3>` +
      (list.length ? `<ul>${list.slice(0, 8).map((t) => `<li><span class="conf">${pct(t.confidence)}</span> ${esc(t.text)}</li>`).join("")}</ul>` : "") +
      (list.length > 8 ? `<p class="muted small">and ${list.length - 8} more</p>` : "");
  };
  $("confusion").addEventListener("click", (e) => { const td = e.target.closest("td[data-a]"); if (td && td.textContent !== "0") open(td); });
  $("confusion").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.matches("td[data-a]")) open(e.target); });
  // Open the most common mistake to start with.
  let worst = null;
  m.forEach((row, i) => row.forEach((v, j) => { if (i !== j && v && (!worst || v > worst[0])) worst = [v, i, j]; }));
  if (worst) open(document.querySelector(`#confusion td[data-a="${worst[1]}"][data-p="${worst[2]}"]`));
}

// The review threshold: coverage against accuracy on the test split.
function threshold() {
  const pts = [];
  for (let c = 0.3; c <= 0.991; c += 0.01) pts.push(stat(c));
  function stat(c) {
    const routed = data.test.filter((t) => t.confidence >= c);
    const right = routed.filter((t) => t.label === t.predicted).length;
    return { c, coverage: routed.length / data.test.length, accuracy: routed.length ? right / routed.length : 1, wrong: routed.length - right, review: data.test.length - routed.length };
  }
  const W = 520, H = 230, L = 44, B = 32, T = 10, R = 12;
  const x = (c) => L + ((c - 0.3) / 0.69) * (W - L - R);
  const y = (v) => T + (1 - v) * (H - T - B);
  const line = (k) => pts.map((p, i) => `${i ? "L" : "M"}${x(p.c).toFixed(1)},${y(p[k]).toFixed(1)}`).join("");
  function draw() {
    const c = Number($("cut").value);
    const s = stat(c);
    $("cutv").textContent = pct(c);
    $("cutstats").innerHTML = [
      [pct(s.coverage), "routed automatically", "ok"],
      [pct(s.accuracy, 1), "of those routed correctly"],
      [s.review.toLocaleString(), "flagged for a person", s.review ? "warn" : ""],
      [s.wrong.toLocaleString(), "routed to the wrong team", s.wrong ? "bad" : "ok"],
    ].map(([b, t, cls]) => `<div class="stat ${cls || ""}"><b>${esc(b)}</b><span>${esc(t)}</span></div>`).join("");
    const grid = [0, 0.25, 0.5, 0.75, 1].map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${pct(v)}</text>`).join("");
    const ticks = [0.3, 0.5, 0.7, 0.9].map((v) => `<text x="${x(v)}" y="${H - 10}" text-anchor="middle">${pct(v)}</text>`).join("");
    $("curve").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Accuracy and coverage by threshold">${grid}${ticks}
      <path class="acc" d="${line("accuracy")}"/><path class="cov" d="${line("coverage")}"/>
      <line class="cut" x1="${x(c)}" x2="${x(c)}" y1="${T}" y2="${H - B}"/>
      <circle class="acc" cx="${x(c)}" cy="${y(s.accuracy)}" r="5"/><circle class="cov" cx="${x(c)}" cy="${y(s.coverage)}" r="5"/>
      <text x="${W - R}" y="${H - 10}" text-anchor="end" class="axis">threshold</text></svg>
      <div class="legend"><span><i class="acc"></i>accuracy of routed tickets</span><span><i class="cov"></i>share routed automatically</span><span><i class="cutk"></i>the API's default is ${pct(meta.review_below)}</span></div>`;
  }
  $("cut").value = meta.review_below;
  $("cut").addEventListener("input", draw);
  draw();
}

function pipeline() {
  const e = data.etl;
  const prof = data.profile.summary;
  const steps = [
    ["Raw export", `${e.input_rows.toLocaleString()} tickets`, "JSON lines from the helpdesk"],
    ["Spark ETL", `${e.output_rows.toLocaleString()} kept`, `${e.dropped_duplicates} duplicates, ${e.dropped_unknown_label} unknown labels and ${e.dropped_too_short} empty tickets dropped; emails, phones and links masked`],
    ["pandas checks", data.profile.failures.length ? `${data.profile.failures.length} failed` : "all passed", `balance ${prof.train_imbalance_ratio}x, ${prof.texts_in_more_than_one_split} leaks, ${prof.texts_with_pii_left} with personal data left`],
    ["LoRA fine-tune", `${data.train.epochs_run} epochs, ${data.train.seconds} s on CPU`, `best validation macro-F1 ${data.train.best_val_macro_f1.toFixed(3)}`],
    ["Evaluation gate", data.eval.passed ? "passed" : "failed", `test macro-F1 ${data.eval.macro_f1.toFixed(3)}, needs ${data.eval.min_macro_f1}`],
    ["Serve and export", "Flask API + ONNX", `POST /v1/classify in Docker; ${(meta.bytes / 1024).toFixed(0)} KB ONNX file, checked against PyTorch`],
  ];
  $("steps").innerHTML = steps.map(([h, b, s], i) => `<div class="step"><span class="n">${i + 1}</span><h3>${esc(h)}</h3><b>${esc(b)}</b><p>${esc(s)}</p></div>`).join("");

  const hist = data.train.history;
  const W = 520, H = 200, L = 40, B = 28, T = 10, R = 40;
  const x = (i) => L + (hist.length > 1 ? (i / (hist.length - 1)) * (W - L - R) : 0);
  const maxLoss = Math.max(...hist.map((h) => h.train_loss));
  const yf = (v) => T + (1 - v) * (H - T - B);
  const yl = (v) => T + (1 - v / maxLoss) * (H - T - B);
  const path = (f) => hist.map((h, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${f(h).toFixed(1)}`).join("");
  $("training").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Training curve">
    ${[0, 0.5, 1].map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${yf(v)}" y2="${yf(v)}"/><text x="${L - 6}" y="${yf(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`).join("")}
    ${hist.map((h, i) => `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${h.epoch}</text>`).join("")}
    <path class="acc" d="${path((h) => yf(h.val_macro_f1))}"/><path class="loss" d="${path((h) => yl(h.train_loss))}"/>
    ${hist.map((h, i) => `<circle class="acc" cx="${x(i)}" cy="${yf(h.val_macro_f1)}" r="3.5"><title>epoch ${h.epoch}: validation macro-F1 ${h.val_macro_f1.toFixed(3)}, loss ${h.train_loss.toFixed(3)}</title></circle>`).join("")}
    </svg><div class="legend"><span><i class="acc"></i>validation macro-F1</span><span><i class="loss"></i>training loss (scaled)</span></div>`;

  $("api").innerHTML = `<tr><th>Ticket</th><th>Category</th><th></th></tr>` + data.examples.map((t) =>
    `<tr><td><b>${esc(t.subject)}</b><br><span class="muted small">${esc(t.body)}</span></td><td>${esc(nice(t.api.category))}<br><span class="muted small">${pct(t.api.confidence)} sure</span></td><td>${t.api.needs_review ? '<span class="badge warn">Needs a person</span>' : '<span class="badge ok">Routed</span>'}</td></tr>`).join("");
}

async function main() {
  [data, meta, vocab] = await Promise.all(["data.json", "model/model.json", "model/vocab.json"].map((u) => fetch(u).then((r) => r.json())));
  vocab.forEach((w, i) => index.set(w, i));
  examples();
  quality();
  threshold();
  pipeline();
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create("model/model.onnx", { executionProviders: ["wasm"] });
  let timer;
  for (const id of ["subject", "body"]) $(id).addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(update, 150); });
  await update();
  await parity();
  document.body.dataset.ready = "1";
}

main().catch((e) => {
  $("status").innerHTML = `<span class="err">The model could not load: ${esc(e.message || e)}</span>`;
  document.body.dataset.ready = "error";
  console.error(e);
});
