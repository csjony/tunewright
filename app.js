// The Tunewright demo: the model this build trained, stored in 8 bits and run in the browser
// with ONNX Runtime Web, and its answers to the tickets written for the test.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const TEAM = { billing: "Billing", account_access: "Account access", bug_report: "Bug reports", feature_request: "Feature requests", shipping: "Shipping" };
const colour = (label) => `--c:var(--${label})`;

// Text cleaning, exactly as tunewright/text.py does it before training and serving.
const CLEAN_RULES = [
  [/[\s\u200b]+/g, " "],
  [/<(style|script)\b[^>]*>[\s\S]*?<\/\1>/g, " "],
  [/<[a-z\/!][^>]{0,2000}>/g, " "],
  [/&nbsp;|&#160;|&#xa0;/g, " "],
  [/&lt;/g, "<"],
  [/&gt;/g, ">"],
  [/&quot;|&#34;/g, '"'],
  [/&#39;|&apos;/g, "'"],
  [/&amp;/g, "&"],
  [/https?:\/\/\S+/g, " <url> "],
  [/[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}/g, " <email> "],
  [/\+?\d[\d ().-]{7,}\d/g, " <phone> "],
  [/[\s\u200b]+/g, " "],
];
function ticketText(subject, body) {
  let text = `${subject || ""} . ${body || ""}`.toLowerCase();
  for (const [re, to] of CLEAN_RULES) text = text.replace(re, to);
  return text.trim().replace(/^[ .]+|[ .]+$/g, "");
}

// The tokenizer: BERT's normalizer and pre-tokenizer, then its word pieces.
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

let session, meta, data;
const index = new Map();

// WordPiece: the longest known piece first, then the rest of the word as "##" pieces.
function pieces(word) {
  if (meta.tokenizer === "WordLevel") return [index.get(word) ?? meta.special.unk];
  if (word.length > 100) return [meta.special.unk];
  const out = [];
  for (let start = 0; start < word.length; ) {
    let end = word.length, id;
    for (; end > start; end--) if ((id = index.get((start ? "##" : "") + word.slice(start, end))) !== undefined) break;
    if (id === undefined) return [meta.special.unk];
    out.push(id);
    start = end;
  }
  return out;
}
const wrap = (groups) => [meta.special.cls, ...groups.flat().slice(0, meta.max_length - 2), meta.special.sep];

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

async function classify(subject, body, explain = false) {
  const tokens = words(ticketText(subject, body)).slice(0, meta.max_length - 2);
  const groups = tokens.map(pieces);
  const [probs] = await logits([wrap(groups)]);
  const best = probs.indexOf(Math.max(...probs));
  let weight = null;
  if (explain) {
    // Leave each word out in turn: how much less sure does it get?
    // The whole ticket goes along: the 8-bit model scales its numbers to the batch, so only
    // answers from the same batch can be compared this finely.
    const [whole, ...without] = await logits([wrap(groups), ...tokens.map((_, i) => wrap(groups.filter((_, j) => j !== i)))]);
    weight = without.map((p) => whole[best] - p[best]);
  }
  return { tokens, probs, best, weight };
}

// ---- Sort a ticket ----
function answer(scores) {
  const order = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const [label, conf] = order[0], ask = conf < meta.review_below;
  $("goes").innerHTML = ask ? `Not sure enough. This one goes to<b>a person</b>It looks most like ${TEAM[label].toLowerCase()}, ${pct(conf)} sure.` : `This goes to<b style="${colour(label)}">${TEAM[label]}</b>${pct(conf)} sure.`;
  $("bins").innerHTML = meta.labels.map((l) => `<div class="bin${l === label && !ask ? " best" : ""}${scores[l] > 0.82 ? " full" : ""}" style="${colour(l)};--p:${pct(scores[l], 1)}"><i><b>${pct(scores[l])}</b></i><span>${TEAM[l]}</span></div>`).join("");
}
const byLabel = (probs) => Object.fromEntries(meta.labels.map((l, i) => [l, probs[i]]));
let pending = 0;
async function update() {
  const turn = ++pending, subject = $("subject").value, body = $("body").value;
  [...$("examples").children].forEach((b, i) => b.setAttribute("aria-pressed", String(data.examples[i].subject === subject && data.examples[i].body === body)));
  if (!session) return;
  if (!ticketText(subject, body)) { $("goes").textContent = "Write a ticket to see where it goes."; $("bins").innerHTML = $("words").innerHTML = $("note").textContent = ""; return; }
  const quick = await classify(subject, body);
  if (turn !== pending) return;
  answer(byLabel(quick.probs));
  const r = await classify(subject, body, true);
  if (turn !== pending) return;
  const top = Math.max(...r.weight), clear = top >= 0.02;
  $("words").innerHTML = r.tokens.map((w, i) => `<span style="--a:${clear ? Math.round((100 * Math.max(0, r.weight[i])) / top) : 0}%">${esc(w)}</span>`).join(" ");
  $("note").textContent = (clear ? "The yellow words mattered most." : "No single word decided it: leave any one out and the answer stays the same.") + " The model runs in your browser, so nothing you type leaves this page.";
}

// ---- The test tickets ----
let cut, chosen;
const state = (t) => (t.confidence < cut ? "ask" : t.predicted === t.category ? "right" : "wrong");
function exam() {
  const T = data.unseen.tickets;
  const n = (s) => T.filter((t) => state(t) === s).length;
  const right = T.filter((t) => t.predicted === t.category).length;
  $("new-h").textContent = `${right} of ${T.length} right on tickets worded unlike its training data`;
  $("squares").innerHTML = meta.labels.map((l) => `<div class="team" style="${colour(l)}"><span>${TEAM[l]}</span><div>${T.map((t, i) => (t.category === l ? `<button type="button" class="sq ${state(t)}" data-i="${i}" aria-pressed="${i === chosen}" aria-label="${esc(t.subject || t.body)}: ${{ right: "sorted correctly", wrong: `sent to ${TEAM[t.predicted]} by mistake`, ask: "left to a person" }[state(t)]}"></button>` : "")).join("")}</div></div>`).join("");
  $("cutv").textContent = pct(cut);
  $("tally").innerHTML = [[n("right"), "sorted to the right team"], [n("wrong"), "sent to the wrong team"], [n("ask"), "left to a person"]].map(([b, l]) => `<div><b>${b}</b><span>${l}</span></div>`).join("");
  const t = T[chosen], s = state(t);
  $("card").innerHTML = `${t.subject ? `<h3>${esc(t.subject)}</h3>` : ""}<blockquote>${esc(t.body)}</blockquote>
    <p>Belongs to <span class="c" style="${colour(t.category)}">${TEAM[t.category]}</span>.</p>
    <p>${s === "ask" ? `The model leaned to ${TEAM[t.predicted]}, only ${pct(t.confidence)} sure, so a person reads it.` : s === "right" ? `The model agreed, ${pct(t.confidence)} sure.` : `The model said <span class="c" style="${colour(t.predicted)}">${TEAM[t.predicted]}</span>, ${pct(t.confidence)} sure. That's a mistake.`}</p>`;
}

// ---- How it was made ----
function made() {
  const e = data.etl, t = data.train, mb = (meta.bytes / 1e6).toFixed(meta.bytes > 1e6 ? 0 : 1);
  $("steps").innerHTML = [
    [`${e.input_rows.toLocaleString()} raw tickets`, "A messy made-up export, with HTML, typos, repeats and labels spelled five ways."],
    [`${e.output_rows.toLocaleString()} after cleaning`, "Spark drops repeats and empty tickets, fixes the labels and hides emails and phone numbers."],
    [`${pct(t.trainable_share, t.trainable_share < 0.1 ? 1 : 0)} of the model trained`, `LoRA teaches a small language model these five teams in ${t.seconds > 90 ? `${Math.round(t.seconds / 60)} minutes` : `${Math.round(t.seconds)} seconds`}, with no graphics card.`],
    [`${pct(data.eval.macro_f1, data.eval.macro_f1 === 1 ? 0 : 1)} on held-back tickets`, `Same kind of tickets as in training, so an easy test (macro-F1). Under ${pct(data.eval.min_macro_f1)}, the build stops.`],
    [`${mb} MB to ship`, "The same model answers over HTTP in a container, and here in your browser."],
  ].map(([b, s]) => `<li><b>${b}</b>${s}</li>`).join("");
  const h = t.history, W = 620, H = 210, x = (i) => 44 + (i / Math.max(1, h.length - 1)) * 556, y = (v) => 12 + (1 - v) * 160;
  $("training").innerHTML = `<p class="muted">The share it got right on tickets kept aside during training, after each pass over the data.</p><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Validation score by round: ${h.map((r) => pct(r.val_macro_f1)).join(", ")}">${[0, 0.5, 1].map((v) => `<line x1="44" x2="600" y1="${y(v)}" y2="${y(v)}" stroke="#deded8"/><text x="36" y="${y(v) + 4}" text-anchor="end">${pct(v)}</text>`).join("")}<polyline points="${h.map((r, i) => `${x(i)},${y(r.val_macro_f1)}`).join(" ")}" fill="none" stroke="#17171a" stroke-width="3"/>${h.map((r, i) => `<circle cx="${x(i)}" cy="${y(r.val_macro_f1)}" r="5" fill="#ffd43b" stroke="#17171a" stroke-width="2"/><text x="${x(i)}" y="200" text-anchor="middle">${r.epoch}</text>`).join("")}</svg>`;
}

// The 8-bit browser model against the container's answers to the example tickets.
async function parity() {
  let same = 0, worst = 0;
  for (const t of data.examples) {
    const r = await classify(t.subject, t.body), i = meta.labels.indexOf(t.api.category);
    if (r.best === i) same++;
    worst = Math.max(worst, Math.abs(r.probs[i] - t.api.confidence));
  }
  const ok = same === data.examples.length;
  $("parity").textContent = ok
    ? `Yes. It just picked the same team as the container for all ${same} example tickets, at most ${(worst * 100).toFixed(1)} points more or less sure. The browser's copy keeps its weights in 8 bits to stay small, so tiny differences are expected.`
    : `Not quite: it disagrees on ${data.examples.length - same} of ${data.examples.length} example tickets.`;
  document.body.dataset.parity = ok ? "ok" : "mismatch";
}

[data, meta] = await Promise.all(["data.json", "model/model.json"].map((u) => fetch(u).then((r) => r.json())));
cut = meta.review_below;
$("cut").value = cut;
chosen = Math.max(0, data.unseen.tickets.findIndex((t) => t.predicted !== t.category && t.confidence >= cut));
$("examples").innerHTML = data.examples.map((t, i) => `<button type="button" data-i="${i}">${esc(t.subject)}</button>`).join("");
const put = (t) => { $("subject").value = t.subject; $("body").value = t.body; };
// The first example's answer comes from the container, so there's something to see while the model loads.
put(data.examples[0]);
answer(data.examples[0].api.scores);
$("note").textContent = "Loading the model into your browser…";
exam(); made(); update();
$("examples").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; const t = data.examples[b.dataset.i]; put(t); if (!session) answer(t.api.scores); update(); });
$("ticket").addEventListener("submit", (e) => e.preventDefault());
let timer;
for (const id of ["subject", "body"]) $(id).addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(update, 160); });
$("cut").addEventListener("input", () => { cut = Number($("cut").value); exam(); });
$("squares").addEventListener("click", (e) => { const b = e.target.closest(".sq"); if (!b) return; chosen = Number(b.dataset.i); exam(); document.querySelector(`.sq[data-i="${chosen}"]`).focus({ preventScroll: true }); });

try {
  const vocab = await fetch("model/vocab.json").then((r) => r.json());
  vocab.forEach((w, i) => index.set(w, i));
  ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create("model/model.onnx", { executionProviders: ["wasm"] });
  await update();
  await parity();
  document.body.dataset.ready = "1";
} catch (e) {
  $("note").textContent = "The model couldn't load in this browser. The example tickets still show the server's answers.";
  document.body.dataset.ready = "error";
  console.error(e);
}
