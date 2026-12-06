/* Asistente Financiero Visual
 * MobileNet (extractor de características) + KNN (clasificador entrenable en el navegador).
 * Inferencia 100 % local. El entrenamiento se guarda en IndexedDB (compatible con Live Server). */

const CAT = window.CATALOG;
const $ = (s) => document.querySelector(s);
const BG = 'NONE';

let net, knn, stream, running = false;
let stableLabel = null, stableCount = 0, counted = false;
let lastAnnounced = null, lastSpoken = 0, noneSince = 0;
let totals = {};
let capTimer = null, saveTimer = null;

const video = $('#video');
const setStatus = (t) => ($('#status').textContent = t);

/* ---------- Utilidades ---------- */
const labelOf = (cur, val, kind) => `${cur}|${val}|${kind}`;
const parse = (l) => { const [cur, val, kind] = l.split('|'); return { cur, val: parseFloat(val), kind }; };
const kindName = (k) => (k === 'billetes' ? 'billete' : 'moneda');

function phrase(label) {
  if (label === BG) return '';
  const { cur, val, kind } = parse(label);
  const c = CAT[cur];
  return `${kindName(kind)} de ${val} ${val === 1 ? c.unit1 : c.unit}`;
}
function money(cur, amount) {
  const c = CAT[cur];
  const n = Math.round(amount * 100) / 100;
  return `${n} ${n === 1 ? c.unit1 : c.unit}`;
}

function speak(text, lang = 'es-MX') {
  if (!$('#voice').checked || !('speechSynthesis' in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang; u.rate = 1;
  speechSynthesis.speak(u);
}
function buzz(p = 150) { if ($('#haptic').checked && navigator.vibrate) navigator.vibrate(p); }

/* ---------- Almacenamiento local (IndexedDB) + exportar/importar ---------- */
const DB = 'billetes-ia', STORE = 'kv';
const idb = () => new Promise((res, rej) => {
  const r = indexedDB.open(DB, 1);
  r.onupgradeneeded = () => r.result.createObjectStore(STORE);
  r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
});
const idbOp = async (mode, fn) => {
  const db = await idb();
  return new Promise((res, rej) => { const q = fn(db.transaction(STORE, mode).objectStore(STORE)); q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); });
};

const f32b64 = (arr) => {
  const u8 = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength); let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
};
const b64f32 = (b) => {
  const s = atob(b), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Float32Array(u.buffer);
};

async function serialize() {
  const ds = knn.getClassifierDataset(), out = {};
  for (const l of Object.keys(ds)) out[l] = { shape: ds[l].shape, data: f32b64(await ds[l].data()) };
  return out;
}
function applyDataset(out) {
  if (!out) return;
  const ds = {};
  for (const l of Object.keys(out)) ds[l] = tf.tensor(b64f32(out[l].data), out[l].shape);
  if (Object.keys(ds).length) { knn.clearAllClasses(); knn.setClassifierDataset(ds); }
}

async function saveDataset() {
  try {
    const out = await serialize();
    await idbOp('readwrite', (st) => st.put(out, 'dataset'));
    setStatus('Entrenamiento guardado');
  } catch { setStatus('No se pudo guardar'); }
}
const saveSoon = () => { clearTimeout(saveTimer); saveTimer = setTimeout(saveDataset, 1500); };

async function loadDataset() {
  let out = null;
  try { out = await idbOp('readonly', (st) => st.get('dataset')); } catch {}
  if (!out) { // respaldo: data/dataset.json incluido en el proyecto
    try { const r = await fetch('data/dataset.json'); if (r.ok) out = await r.json(); } catch {}
  }
  applyDataset(out);
}

async function exportDataset() {
  const blob = new Blob([JSON.stringify(await serialize())], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'dataset.json'; a.click();
  URL.revokeObjectURL(a.href);
}
async function importDataset(file) {
  try {
    applyDataset(JSON.parse(await file.text()));
    renderCounts(); await saveDataset();
  } catch { setStatus('Archivo inválido'); }
}

/* ---------- Inicio ---------- */
async function init() {
  await tf.ready();
  net = await mobilenet.load({ version: 2, alpha: 1.0 });
  knn = knnClassifier.create();
  await loadDataset();
  buildTrainUI();
  renderCounts();
  setStatus(knn.getNumClasses() ? 'Listo' : 'Sin entrenar: ve a "Entrenar"');
}

async function startCam() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    video.srcObject = stream; await video.play();
    running = true; tick();
    $('#btnCam').textContent = 'Detener cámara';
    setStatus('Cámara activa');
    speak('Cámara iniciada');
  } catch (e) {
    setStatus('No se pudo acceder a la cámara'); speak('No se pudo acceder a la cámara');
  }
}
function stopCam() {
  running = false;
  stream?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  $('#btnCam').textContent = 'Iniciar cámara';
  setStatus('Cámara detenida');
}

/* ---------- Bucle de detección ---------- */
async function tick() {
  if (!running) return;
  if (knn.getNumClasses() > 0 && video.readyState >= 2) {
    const img = tf.browser.fromPixels(video);
    const act = net.infer(img, true);
    const res = await knn.predictClass(act, 5);
    img.dispose(); act.dispose();
    handle(res.label, res.confidences[res.label]);
  }
  setTimeout(tick, 250);
}

function handle(label, conf) {
  const min = $('#conf').value / 100, now = Date.now();
  const isNone = label === BG || conf < min;

  if (isNone) {
    stableLabel = null; stableCount = 0;
    if (!noneSince) noneSince = now;
    if (now - noneSince > 1200) { counted = false; lastAnnounced = null; }
    $('#result').textContent = '—';
    return;
  }
  noneSince = 0;
  if (label === stableLabel) stableCount++; else { stableLabel = label; stableCount = 1; counted = false; }
  if (stableCount < 3) return; // estabilidad: 3 lecturas consecutivas (~0.75 s)

  const { cur, val } = parse(label), lang = CAT[cur].lang;
  $('#result').textContent = `${val} ${CAT[cur].unit} · ${cur}`;
  const repeatMs = $('#rep').value * 1000;

  if ($('#mode').value === 'sum') {
    if (!counted) {
      counted = true;
      totals[cur] = (totals[cur] || 0) + val;
      renderTotal(); buzz(200);
      speak(`${phrase(label)}. Total ${money(cur, totals[cur])}`, lang);
      lastSpoken = now;
    }
  } else if (label !== lastAnnounced || now - lastSpoken > repeatMs) {
    lastAnnounced = label; lastSpoken = now; buzz(200);
    speak(phrase(label), lang);
  }
}

function renderTotal() {
  const parts = Object.entries(totals).map(([c, v]) => money(c, v));
  $('#total').textContent = parts.join(' · ') || '0';
}

/* ---------- Entrenamiento ---------- */
function buildTrainUI() {
  const sc = $('#selCur');
  sc.innerHTML = Object.entries(CAT).map(([k, c]) => `<option value="${k}">${k} · ${c.nombre}</option>`).join('');
  const fillVals = () => {
    const vals = CAT[sc.value][$('#selKind').value];
    $('#selVal').innerHTML = vals.map((v) => `<option value="${v}">${v}</option>`).join('');
    updateInfo();
  };
  sc.onchange = fillVals; $('#selKind').onchange = fillVals; $('#selVal').onchange = updateInfo;
  fillVals();
}
const currentLabel = () => labelOf($('#selCur').value, $('#selVal').value, $('#selKind').value);

function updateInfo() {
  const n = knn?.getClassExampleCount()[currentLabel()] || 0;
  $('#captureInfo').textContent = `Ejemplos de esta clase: ${n} (recomendado: 40 o más)`;
}

function renderCounts() {
  const counts = knn.getClassExampleCount();
  const rows = Object.keys(counts).sort().map((l) => {
    const name = l === BG ? 'Fondo vacío' : `${parse(l).cur} ${parse(l).val} (${kindName(parse(l).kind)})`;
    return `<tr><td>${name}</td><td>${counts[l]}</td></tr>`;
  });
  $('#counts tbody').innerHTML = rows.join('') || '<tr><td colspan="2">Sin ejemplos aún</td></tr>';
  updateInfo();
}

function addExample(label) {
  if (!video.srcObject) { setStatus('Inicia la cámara primero'); return; }
  const img = tf.browser.fromPixels(video);
  const act = net.infer(img, true);
  knn.addExample(act, label);
  img.dispose(); act.dispose();
  renderCounts();
}
function holdCapture(btn, getLabel) {
  const start = (e) => {
    e.preventDefault(); btn.classList.add('active');
    addExample(getLabel()); capTimer = setInterval(() => addExample(getLabel()), 150);
  };
  const stop = () => { if (capTimer) { clearInterval(capTimer); capTimer = null; btn.classList.remove('active'); saveSoon(); } };
  btn.addEventListener('pointerdown', start);
  ['pointerup', 'pointerleave', 'pointercancel'].forEach((ev) => btn.addEventListener(ev, stop));
}

/* ---------- Eventos ---------- */
function switchTab(train) {
  $('#tabDetect').setAttribute('aria-selected', !train);
  $('#tabTrain').setAttribute('aria-selected', train);
  $('#paneDetect').hidden = train; $('#paneTrain').hidden = !train;
}
$('#tabDetect').onclick = () => switchTab(false);
$('#tabTrain').onclick = () => switchTab(true);
$('#btnCam').onclick = () => (running ? stopCam() : startCam());
$('#btnReset').onclick = () => { totals = {}; renderTotal(); counted = false; speak('Suma reiniciada'); };
$('#mode').onchange = (e) => {
  const sum = e.target.value === 'sum';
  $('#totalBox').hidden = !sum; $('#btnReset').hidden = !sum;
  speak(sum ? 'Modo suma acumulada' : 'Modo individual');
};
$('#conf').oninput = (e) => ($('#confVal').textContent = e.target.value);
$('#rep').oninput = (e) => ($('#repVal').textContent = e.target.value);

holdCapture($('#btnCapture'), currentLabel);
holdCapture($('#btnBg'), () => BG);
$('#btnSave').onclick = saveDataset;
$('#btnExport').onclick = exportDataset;
$('#btnImport').onclick = () => $('#fileImport').click();
$('#fileImport').onchange = (e) => e.target.files[0] && importDataset(e.target.files[0]);
$('#btnClassClear').onclick = () => {
  const l = currentLabel();
  if (knn.getClassExampleCount()[l]) { knn.clearClass(l); renderCounts(); saveSoon(); }
};
$('#btnWipe').onclick = async () => {
  if (!confirm('¿Borrar todo el entrenamiento?')) return;
  knn.clearAllClasses(); renderCounts();
  try { await idbOp('readwrite', (st) => st.delete('dataset')); } catch {}
};
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !$('#paneTrain').hidden && !e.repeat && e.target.tagName !== 'SELECT') {
    e.preventDefault(); addExample(currentLabel());
  }
});

init();