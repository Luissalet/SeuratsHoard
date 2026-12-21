// The side panel: reference pictures, generation with the language model (and the instant builders), exports and
// settings. `ctx` comes from app.js (the editor, the open model, openModel, flushSave, the event bus...).

import { $, el, api, toast, fail, modal, confirmBox, nf, store } from './ui.js';
import { initParts } from './parts.js';

const ROLES = [
  ['front', 'Frente'], ['side', 'Lado (izquierdo)'], ['top', 'Arriba'], ['back', 'Detrás'], ['extra', 'Extra'],
  ['sheet', 'Hoja o animación (todas sus vistas)'], ['view', 'Vista libre (se calibra)'], ['none', 'No usar'],
];
const ROLE_ORDER = { sheet: -1, front: 0, side: 1, top: 2, back: 3, extra: 4, view: 5 };
const VIEW_ROLES = [['front', 'Frente'], ['back', 'Detrás'], ['side', 'Lado'], ['view', 'Vista libre'], ['none', 'No usar']];
const MAX_REFS = 6;
const JOB_STATUS = { queued: 'En cola', running: 'Trabajando', done: 'Hecho', failed: 'Error', cancelled: 'Cancelado' };
const START_LABEL = { auto: 'automático', inflate: 'inflar', hull: 'silueta', extrude: 'extruir', empty: 'vacío', current: 'modelo actual' };

let ctx;
// sheets: per reference id, the grid and the sides chosen in «Fotogramas» ({cols, rows, views: [{role, frames}]})
const refs = { list: [], roles: store('roles') || {}, sheets: store('sheets') || {} };
const job = { id: null, data: null, timer: null, watching: false, started: 0 };

export function initPanels(context, { resume = true } = {}) {
  ctx = context;
  initTabs();
  initReferences();
  initGenerate();
  initExport();
  initSettings();
  initGlobalDrop();
  initParts(ctx, { generate: startGeneration });
  ctx.bus.addEventListener('status', (e) => { renderLlm(e.detail); fillSettings(e.detail.settings, false); });
  if (ctx.state.status) { renderLlm(ctx.state.status); fillSettings(ctx.state.status.settings, true); }
  ctx.bus.addEventListener('model', () => { renderDest(); refreshExport(); });
  ctx.bus.addEventListener('saved', () => refreshExport());
  const initialReferences = loadReferences();
  ctx.openReference = async (id, frames, current, arrived, closed) => {
    await initialReferences;
    if (!current()) return false;
    const ref = refs.list.find((r) => r.id === id);
    if (!ref) return false;
    ctx.showTab('refs');
    (frames ? showFrames : showReference)(ref, arrived).catch(fail).finally(closed);
    return true;
  };
  ctx.openGeneration = async (id, current, arrived) => {
    const data = await api(`/api/jobs/${id}`);
    if (!current()) return false;
    clearTimeout(job.timer);
    Object.assign(job, { id, data, watching: false });
    ctx.showTab('gen');
    renderJob(data);
    const active = data.status === 'running' || data.status === 'queued';
    renderBusy(active);
    if (active) job.timer = setTimeout(pollJob, 1000);
    arrived($('job'), data.model_name || $('tab-gen').textContent.trim());
    return true;
  };
  ctx.openExport = (format) => {
    ctx.showTab('export');
    if (!format) return $('pane-export');
    const spin = format === 'gif' || format === 'webm';
    if (spin) $('spin-format').value = format;
    const row = (spin ? $('btn-spin') : document.querySelector(`[data-export="${format}"]`)).closest('.export-row');
    row.tabIndex = -1;
    return row;
  };
  if (resume) resumeJob();
}

// ================================================================= tabs
function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.tab'));
  const show = (name) => {
    for (const t of tabs) {
      const active = t.dataset.tab === name;
      t.classList.toggle('active', active);
      t.setAttribute('aria-selected', String(active));
      t.tabIndex = active ? 0 : -1;
    }
    for (const p of document.querySelectorAll('.pane')) p.classList.toggle('active', p.dataset.pane === name);
    store('tab', name);
    if (name === 'export') refreshExport(true);
    if (name === 'gen') { renderGenRefs(); ctx.loadStatus(); }
  };
  for (const [index, tab] of tabs.entries()) {
    tab.addEventListener('click', () => show(tab.dataset.tab));
    tab.addEventListener('keydown', (event) => {
      const targets = {
        ArrowRight: (index + 1) % tabs.length, ArrowLeft: (index - 1 + tabs.length) % tabs.length,
        Home: 0, End: tabs.length - 1,
      };
      if (!Object.hasOwn(targets, event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      const target = tabs[targets[event.key]];
      show(target.dataset.tab);
      target.focus();
    });
  }
  document.addEventListener('click', (e) => {
    const g = e.target.closest('[data-goto]');
    if (g) { e.preventDefault(); show(g.dataset.goto); }
  });
  ctx.showTab = show;
  const last = store('tab');
  show(tabs.find((tab) => tab.dataset.tab === last)?.dataset.tab || 'refs');
}

const paneVisible = (name) => document.querySelector(`.pane[data-pane="${name}"]`).classList.contains('active');

// ================================================================= references
function initReferences() {
  const drop = $('drop');
  drop.addEventListener('click', (e) => { if (e.target.id !== 'pick-refs') $('file-refs').click(); });
  $('pick-refs').addEventListener('click', (e) => { e.preventDefault(); $('file-refs').click(); });
  $('file-refs').addEventListener('change', (e) => { const files = [...e.target.files]; e.target.value = ''; uploadReferences(files); });
  for (const ev of ['dragenter', 'dragover']) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); });
  for (const ev of ['dragleave', 'drop']) drop.addEventListener(ev, () => drop.classList.remove('over'));
}

async function loadReferences() {
  try {
    const res = await api('/api/references');
    refs.list = res.references || [];
    // roles of references that no longer exist go away; a first visit uses the newest picture as the front
    const ids = new Set(refs.list.map((r) => r.id));
    for (const k of Object.keys(refs.roles)) if (!ids.has(k)) delete refs.roles[k];
    for (const k of Object.keys(refs.sheets)) if (!ids.has(k)) delete refs.sheets[k];
    store('sheets', refs.sheets);
    if (refs.list.length && !refs.list.some((r) => refs.roles[r.id])) refs.roles[refs.list[0].id] = 'front';
    saveRoles();
  } catch (err) { fail(err); }
  renderReferences();
}

const roleOf = (id) => refs.roles[id] || 'none';
function saveRoles() { store('roles', refs.roles); }

function setRole(id, role) {
  refs.roles[id] = role;
  saveRoles();
  renderReferences();
}

function usedReferences() {
  return refs.list.filter((r) => roleOf(r.id) !== 'none')
    .sort((a, b) => ROLE_ORDER[roleOf(a.id)] - ROLE_ORDER[roleOf(b.id)]);
}

function roleSelect(r, cls = 'role') {
  const sel = el('select', { class: cls, 'aria-label': `Papel de ${r.name}` },
    ...ROLES.map(([v, label]) => el('option', { value: v, text: label })));
  sel.value = roleOf(r.id);
  sel.addEventListener('change', () => setRole(r.id, sel.value));
  return sel;
}

function renderReferences() {
  const grid = $('ref-grid');
  grid.replaceChildren();
  $('refs-empty').hidden = refs.list.length > 0;
  for (const r of refs.list) {
    const role = roleOf(r.id);
    const card = el('div', { class: `ref${role !== 'none' ? ' used' : ''}${role === 'front' ? ' front' : ''}`, 'data-ref': r.id },
      el('div', { class: 'ref-thumb checker' },
        el('a', { class: 'ref-open', href: `#/reference/${r.id}`, title: 'Ver grande y cómo la lee el modelo' },
          el('img', { src: `/references/${r.id}/thumb.png?side=256`, alt: r.name, loading: 'lazy' })),
        el('button', { class: 'ref-del', title: 'Eliminar la referencia', 'aria-label': 'Eliminar', text: '×',
          onclick: (e) => { e.stopPropagation(); deleteReference(r); } })),
      el('div', { class: 'ref-body' },
        el('div', { class: 'ref-name', title: r.name }, r.name, el('small', { text: `${r.width}×${r.height}` })),
        roleSelect(r),
        el('a', { class: 'ref-frames', href: `#/reference/${r.id}/frames`, text: refs.sheets[r.id] ? 'Fotogramas ✓' : 'Fotogramas',
          title: 'Leer cada fotograma de una animación o cada celda de una hoja de sprites y elegir qué lado muestra cada uno' })));
    grid.append(card);
  }
  renderGenRefs();
}

async function uploadReferences(files) {
  const images = files.filter((f) => /^image\//.test(f.type) || /\.(png|jpe?g|gif|webp|bmp)$/i.test(f.name));
  if (!images.length) { toast('Elige imágenes PNG o JPG.', 'err'); return; }
  const added = [];
  for (const f of images) {
    try {
      const meta = await api(`/api/references?name=${encodeURIComponent(f.name.replace(/\.[^.]+$/, ''))}`, { method: 'POST', raw: f, type: f.type || 'application/octet-stream' });
      added.push(meta);
    } catch (err) { fail(Object.assign(err, { message: `${f.name}: ${err.message}` })); }
  }
  if (!added.length) return;
  // the pictures just uploaded are the ones to use: the first is the front, the rest extra views
  for (const k of Object.keys(refs.roles)) refs.roles[k] = 'none';
  added.forEach((m, i) => { refs.roles[m.id] = i === 0 ? 'front' : (i < MAX_REFS ? 'extra' : 'none'); });
  saveRoles();
  await loadReferences();
  toast(added.length === 1 ? `Subida: ${added[0].name}` : `Subidas ${added.length} imágenes`, 'ok');
}

async function deleteReference(r) {
  if (!await confirmBox('Eliminar referencia', `¿Eliminar «${r.name}»? Los modelos hechos con ella no cambian.`, 'Eliminar', true)) return;
  try {
    await api(`/api/references/${r.id}`, { method: 'DELETE' });
    delete refs.roles[r.id];
    saveRoles();
    await loadReferences();
  } catch (err) { fail(err); }
}

async function showReference(r, arrived) {
  const size = el('input', { type: 'range', min: '8', max: '96', value: $('gen-size').value });
  const colors = el('input', { type: 'range', min: '2', max: '48', value: $('gen-colors').value });
  const sizeOut = el('output', { text: size.value }), colorsOut = el('output', { text: colors.value });
  const indexed = el('img', { alt: 'Así lo lee el modelo' });
  const caption = el('figcaption');
  const name = el('input', { type: 'text', value: r.name, maxlength: '120' });
  let t = null;
  const update = () => {
    sizeOut.textContent = size.value; colorsOut.textContent = colors.value;
    caption.textContent = `Así lo lee el modelo: ${size.value} px como máximo, ${colors.value} colores`;
    clearTimeout(t);
    t = setTimeout(() => { indexed.src = `/api/references/${r.id}/indexed.png?max_side=${size.value}&colors=${colors.value}`; }, 120);
  };
  size.addEventListener('input', update);
  colors.addEventListener('input', update);
  update();
  const res = await modal({
    title: r.name, wide: true,
    onOpen: (dialog) => {
      const title = dialog.querySelector('h2');
      title.tabIndex = -1;
      arrived?.(title, r.name);
    },
    body: [
      el('label', { class: 'field' }, el('span', { text: 'Nombre' }), name),
      el('div', { class: 'ref-detail' },
        el('figure', {}, el('div', { class: 'imgbox checker' }, el('img', { src: `/references/${r.id}`, alt: r.name })),
          el('figcaption', { text: `Original: ${r.width} × ${r.height} px` })),
        el('figure', {}, el('div', { class: 'imgbox checker' }, indexed), caption)),
      el('div', { class: 'ref-controls' },
        el('label', { class: 'field' }, el('span', {}, 'Tamaño ', sizeOut, ' voxels'), size),
        el('label', { class: 'field' }, el('span', {}, 'Colores ', colorsOut), colors)),
      el('p', { text: 'Tamaño y colores se copian al formulario de Generar.' }),
    ],
    buttons: [{ label: 'Cerrar', value: null }, { label: 'Usar como frente', value: 'front' }, { label: 'Guardar', value: 'save', kind: 'primary' }],
  });
  clearTimeout(t);
  // whatever the button, keep the size/colours chosen here
  $('gen-size').value = size.value; $('gen-colors').value = colors.value; syncOutputs();
  if (!res) return;
  try {
    const newName = name.value.trim();
    if (newName && newName !== r.name) await api(`/api/references/${r.id}/rename`, { method: 'POST', body: { name: newName } });
    if (res.value === 'front') {
      for (const x of refs.list) if (roleOf(x.id) === 'front') refs.roles[x.id] = 'extra';
      refs.roles[r.id] = 'front';
      saveRoles();
    }
    await loadReferences();
  } catch (err) { fail(err); }
}

// ================================================================= frames of animations and sprite sheets
async function showFrames(r, arrived) {
  const saved = refs.sheets[r.id] || {};
  const cols = el('input', { type: 'number', min: '0', max: '64', value: String(saved.cols || 0) });
  const rows = el('input', { type: 'number', min: '0', max: '64', value: String(saved.rows || 0) });
  const img = el('img', { alt: 'Fotogramas numerados' });
  const info = el('p', { class: 'pane-tip', text: 'Leyendo los fotogramas…' });
  const table = el('table', { class: 'views-table' });
  let views = saved.views && saved.views.length ? saved.views.map((v) => ({ ...v })) : null;
  let count = 0;
  const renderViews = () => {
    table.replaceChildren(el('tr', {}, el('th', { text: 'Lado' }), el('th', { text: 'Fotogramas (el primero es el principal; los demás, poses)' })));
    (views || []).forEach((v, i) => {
      const sel = el('select', { 'aria-label': 'Lado' }, ...VIEW_ROLES.map(([val, label]) => el('option', { value: val, text: label })));
      sel.value = v.role;
      sel.addEventListener('change', () => { views[i].role = sel.value; });
      const fr = el('input', { type: 'text', value: (v.frames || []).join(', '), 'aria-label': 'Fotogramas' });
      fr.addEventListener('change', () => {
        views[i].frames = fr.value.split(/[\s,;]+/).map((x) => parseInt(x, 10)).filter((x) => Number.isInteger(x) && x >= 0 && x < count);
      });
      table.append(el('tr', {}, el('td', {}, sel), el('td', {}, fr)));
    });
    table.append(el('tr', {}, el('td', { colspan: '2' }, el('button', { type: 'button', class: 'btn small', text: '+ Añadir lado',
      onclick: () => { views = views || []; views.push({ role: 'view', frames: [] }); renderViews(); } }))));
  };
  const load = async (keep) => {
    try {
      const q = `cols=${parseInt(cols.value, 10) || 0}&rows=${parseInt(rows.value, 10) || 0}`;
      const res = await api(`/api/references/${r.id}/frames?${q}`);
      count = res.count;
      img.src = `/api/references/${r.id}/frames.png?${q}&t=${Date.now()}`;
      const kind = res.kind === 'animation' ? 'Animación' : res.kind === 'grid' ? 'Hoja de sprites' : 'Imagen suelta';
      info.textContent = `${kind}: ${res.count} fotogramas${res.kind === 'grid' ? ` en ${res.rows} filas y ${res.cols} columnas` : ''}. `
        + 'Cada lado se usa como otra cámara del mismo modelo; su primer fotograma es el principal y los demás cuentan como poses (pasos de la animación).';
      if (!keep || !views) views = res.views.map((v) => ({ ...v }));
      renderViews();
    } catch (err) { fail(err); info.textContent = err.message; }
  };
  load(true);
  const res = await modal({
    title: `Fotogramas de «${r.name}»`, wide: true,
    onOpen: (dialog) => {
      const title = dialog.querySelector('h2');
      title.tabIndex = -1;
      arrived?.(title, r.name);
    },
    body: [el('div', { class: 'frames-box' },
      el('div', { class: 'frames-grid' }, el('label', {}, 'Columnas ', cols), el('label', {}, 'Filas ', rows),
        el('small', { text: '0 = las encuentra sola' }),
        el('button', { type: 'button', class: 'btn small', text: 'Volver a detectar', onclick: () => load(false) })),
      el('div', { class: 'imgbox' }, img), info, table)],
    buttons: [{ label: 'Cerrar', value: null }, { label: 'Quitar la hoja', value: 'clear' }, { label: 'Usar como vistas', value: 'use', kind: 'primary' }],
  });
  if (!res) return;
  if (res.value === 'clear') {
    delete refs.sheets[r.id];
    if (roleOf(r.id) === 'sheet') refs.roles[r.id] = 'front';
  } else {
    refs.sheets[r.id] = { cols: parseInt(cols.value, 10) || 0, rows: parseInt(rows.value, 10) || 0,
      views: (views || []).filter((v) => v.role !== 'none' && v.frames && v.frames.length) };
    refs.roles[r.id] = 'sheet';
    toast('La hoja se usará con todas sus vistas al generar y al calibrar.', 'ok');
  }
  store('sheets', refs.sheets);
  saveRoles();
  renderReferences();
}

// what is sent for a reference: its role and, for a sheet, the grid and the sides chosen
function refEntry(r) {
  const role = roleOf(r.id);
  const e = { id: r.id, role };
  const sh = refs.sheets[r.id];
  if (role === 'sheet' && sh) {
    if (sh.views && sh.views.length) e.views = sh.views;
    if (sh.cols) e.cols = sh.cols;
    if (sh.rows) e.rows = sh.rows;
  }
  return e;
}

// ================================================================= camera calibration
async function calibrateCamera(btn) {
  const m = ctx.current();
  if (!m || m.preview) { toast('Abre un modelo guardado primero.', 'err'); return; }
  const used = usedReferences().filter((r) => ['front', 'back', 'side', 'view', 'sheet'].includes(roleOf(r.id))).slice(0, MAX_REFS);
  if (!used.length) { toast('Elige sprites con papel Frente, Detrás, Lado, Vista libre u Hoja.', 'err'); return; }
  btn.disabled = true;
  toast('Calibrando la cámara de cada sprite…');
  try {
    await ctx.flushSave();
    const res = await api(`/api/models/${m.id}/calibrate`, { method: 'POST', body: { references: used.map(refEntry) } });
    const deg = (v) => (v === null || v === undefined ? '—' : `${Math.round(v)}°`);
    const rows = res.cameras.map((c) => el('tr', {},
      el('td', { text: c.role }), el('td', { text: c.name }),
      el('td', { text: `${deg(c.before.yaw)} / ${deg(c.before.pitch)} · ${c.before.iou.toFixed(2)}` }),
      el('td', { text: `${deg(c.yaw)} / ${deg(c.pitch)} · ${c.iou.toFixed(2)}` })));
    const s = res.suggested_settings || {};
    const out = await modal({
      title: 'Cámara de los sprites', wide: true,
      body: [
        el('p', { text: `Coincidencia media: ${res.match_before.toFixed(2)} con las cámaras actuales → ${res.match.toFixed(2)} con las calibradas.` }),
        el('table', { class: 'cal-table' }, el('tr', {}, el('th', { text: 'Lado' }), el('th', { text: 'Sprite' }),
          el('th', { text: 'Antes (giro / altura, coincidencia)' }), el('th', { text: 'Calibrada' })), ...rows),
        el('img', { class: 'cal-img', src: res.image, alt: 'Cada sprite junto al modelo desde su cámara calibrada' }),
        el('p', { text: `Alturas propuestas: frente y detrás ${s.sprite_pitch ?? '—'}°, lado ${s.sprite_side_pitch ?? '—'}°.` }),
      ],
      buttons: [{ label: 'Cerrar', value: null }, { label: 'Guardar las alturas en Ajustes', value: 'apply', kind: 'primary' }],
    });
    if (out && out.value === 'apply') {
      const body = Object.fromEntries(Object.entries(s).filter(([, v]) => v !== null && v !== undefined));
      const saved = await api('/api/settings', { method: 'POST', body });
      ctx.setSettings(saved);
      fillSettings(saved, false);
      toast('Alturas de cámara guardadas en Ajustes.', 'ok');
    }
  } catch (err) { fail(err); }
  btn.disabled = false;
}

// ================================================================= generate
function initGenerate() {
  for (const id of ['gen-size', 'gen-colors', 'gen-rounds']) $(id).addEventListener('input', syncOutputs);
  $('gen-start').addEventListener('change', renderDest);
  for (const r of document.querySelectorAll('input[name="gen-dest"]')) r.addEventListener('change', renderDest);
  $('gen-prompt').value = store('prompt') || '';
  $('gen-prompt').addEventListener('input', () => store('prompt', $('gen-prompt').value));
  $('btn-generate').addEventListener('click', () => startGeneration());
  for (const b of document.querySelectorAll('[data-build]')) b.addEventListener('click', () => quickBuild(b.dataset.build, b));
  $('btn-calibrate').addEventListener('click', (e) => calibrateCamera(e.currentTarget));
  $('gen-method').addEventListener('change', syncMethod);
  syncMethod();
}

// a scene by parts may be up to 256 voxels a side (each of its objects up to 128)
function syncMethod() {
  const scene = $('gen-method').value === 'scene';
  $('gen-size').max = scene ? '256' : '128';
  if (scene && parseInt($('gen-size').value, 10) < 64) $('gen-size').value = '128';
  syncOutputs();
}

function syncOutputs() {
  $('gen-size-out').textContent = $('gen-size').value;
  $('gen-colors-out').textContent = $('gen-colors').value;
  $('gen-rounds-out').textContent = $('gen-rounds').value;
}

function renderDest() {
  const current = $('gen-start').value === 'current';
  const newRadio = document.querySelector('input[name="gen-dest"][value="new"]');
  const intoRadio = document.querySelector('input[name="gen-dest"][value="into"]');
  if (current) intoRadio.checked = true;
  newRadio.disabled = current;
  newRadio.parentElement.classList.toggle('disabled', current);
  const m = ctx.current();
  intoRadio.parentElement.lastChild.textContent = ` Nueva versión de «${m ? m.name : 'el modelo abierto'}»`;
  $('gen-name').disabled = intoRadio.checked;
}

function renderGenRefs() {
  const box = $('gen-refs');
  box.replaceChildren();
  const used = usedReferences();
  if (!used.length) {
    box.append(el('div', { class: 'empty' }, 'Ninguna referencia elegida: se construirá solo con la descripción (un objeto o una escena). ', el('a', { href: '#', 'data-goto': 'refs', text: 'Sube o elige una' }), '.'));
  }
  used.forEach((r, i) => {
    const row = el('div', { class: 'gen-ref' },
      el('img', { src: `/references/${r.id}/thumb.png?side=96`, alt: '' }),
      el('span', { title: r.name, text: r.name + (i >= MAX_REFS ? ' (sobra: máx. 6)' : '') }),
      roleSelect(r));
    box.append(row);
  });
  if (used.length && !used.some((r) => roleOf(r.id) === 'front')) {
    box.append(el('small', { text: 'Ninguna es «Frente»: se usará la primera como frente.' }));
  }
}

function renderLlm(status) {
  const llm = status && status.llm;
  const line = $('llm-line');
  if (!llm) { line.dataset.state = 'unknown'; $('llm-text').textContent = 'Sin datos del modelo.'; return; }
  if (llm.available) {
    line.dataset.state = 'ok';
    const who = [llm.model, llm.provider].filter(Boolean).join(', ') || 'el modelo de la familia';
    $('llm-text').textContent = `Responderá ${who}${llm.url ? ` (${llm.url})` : ''}.`;
  } else {
    line.dataset.state = 'off';
    $('llm-text').textContent = `Ahora mismo no hay modelo disponible. ${llm.reason || ''}`.trim();
  }
}

function genParams() {
  const used = usedReferences().slice(0, MAX_REFS);
  const start = $('gen-start').value;
  const into = document.querySelector('input[name="gen-dest"]:checked').value === 'into' || start === 'current';
  const m = ctx.current();
  const side = parseInt($('gen-size').value, 10);
  if ($('gen-method').value === 'scene') {
    return {
      references: used.map(refEntry), prompt: $('gen-prompt').value.trim(), name: into ? '' : $('gen-name').value.trim(),
      into: into && m && m.id ? m.id : '', method: 'scene', rounds: Math.min(1, parseInt($('gen-rounds').value, 10)),
      effort: $('gen-effort').value, size: [side, Math.max(16, Math.round(side / 2)), side], start: 'auto',
    };
  }
  return {
    references: used.map(refEntry),
    calibrate: $('gen-calibrate').checked,
    prompt: $('gen-prompt').value.trim(),
    name: into ? '' : $('gen-name').value.trim(),
    into: into && m ? m.id : '',
    start,
    rounds: parseInt($('gen-rounds').value, 10),
    max_side: parseInt($('gen-size').value, 10),
    colors: parseInt($('gen-colors').value, 10),
    effort: $('gen-effort').value,
    // automatic: sprites with a side view are built by parts, anything else by the method of the settings
    ...($('gen-method').value === 'auto' ? {} : { method: $('gen-method').value }),
    target: $('gen-target').value,
    // with game sprites as the target the grid follows the sprites (about one voxel per pixel)
    ...((used.length && !['code', 'agent'].includes($('gen-method').value)) || spriteTarget(used) ? {} : { size: Array(3).fill(parseInt($('gen-size').value, 10)) }),
  };
}

// what the independent check of a parts plan said about how the sprite was read
function checkText(c) {
  const wrong = (c.wrong || []).map((w) => `«${w.part}» es en realidad ${w.really || '?'}`);
  const missing = (c.missing || []).map((m) => `falta: ${m}`);
  const all = [...wrong, ...missing];
  if (!all.length && c.verdict !== 'redo') return 'Comprobación independiente: la lectura del sprite es correcta.';
  return `Comprobación independiente: ${all.join('; ') || 'lectura equivocada'}${c.verdict === 'redo' ? ' (pide rehacer el plan)' : ''}.`;
}

function spriteTarget(used) {
  const t = $('gen-target').value;
  if (t === 'free' || !['agent', 'auto', 'parts'].includes($('gen-method').value)) return false;
  const views = used.filter((r) => ['front', 'back', 'side', 'view', 'sheet'].includes(roleOf(r.id)));
  if (!views.length) return false;
  // a sheet is judged frame by frame (each cell is a small sprite), a single picture by its size
  return t === 'sprite' || views.every((r) => roleOf(r.id) === 'sheet' || Math.max(r.width || 999, r.height || 999) <= 160);
}

async function startGeneration(params) {
  params = params || genParams();
  if (!params.references.length && !params.prompt) { toast('Elige una referencia (pestaña Referencias) o describe qué construir.', 'err'); return; }
  if (!params.references.length && !['auto', 'empty', 'current'].includes(params.start)) params.start = 'auto';
  if (job.data && (job.data.status === 'running' || job.data.status === 'queued')) {
    toast('Ya hay una generación en marcha.', 'err'); return;
  }
  const btn = $('btn-generate');
  btn.disabled = true;
  try {
    if (params.into) await ctx.flushSave();
    const res = await api('/api/generate', { method: 'POST', body: params });
    // show the new job at once instead of the previous one until the first poll
    renderJob({ id: res.job_id, status: 'queued', step: 'en cola', log: [], rounds: [], created: Date.now() / 1000, params });
    renderBusy(true);
    watchJob(res.job_id, true);
  } catch (err) { fail(err); btn.disabled = false; }
}

async function quickBuild(mode, btn) {
  const used = usedReferences();
  const front = used.find((r) => roleOf(r.id) === 'front') || used[0];
  if (!front) { toast('Elige una referencia como «Frente» primero.', 'err'); return; }
  const side = used.find((r) => roleOf(r.id) === 'side');
  const top = used.find((r) => roleOf(r.id) === 'top');
  if (mode === 'hull' && !side) { toast('La silueta necesita además una referencia con papel «Lado».', 'err'); return; }
  btn.disabled = true;
  try {
    const body = { reference_id: front.id, mode, max_side: parseInt($('gen-size').value, 10), colors: parseInt($('gen-colors').value, 10) };
    if (side && mode === 'hull') body.side_id = side.id;
    if (top && mode === 'hull') body.top_id = top.id;
    const name = $('gen-name').value.trim();
    if (name) body.name = name;
    const m = await api('/api/build', { method: 'POST', body });
    await ctx.refreshModels();
    await ctx.openModel(m.id);
    toast(`Hecho: «${m.name}», ${nf.format(m.count)} voxels. Abierto en el editor.`, 'ok');
  } catch (err) { fail(err); }
  btn.disabled = false;
}

async function resumeJob() {
  try {
    const { jobs } = await api('/api/jobs');
    const live = (jobs || []).find((j) => j.status === 'running' || j.status === 'queued');
    if (live) { watchJob(live.id, true); return; }
    const recent = (jobs || [])[0];
    if (recent && Date.now() / 1000 - recent.created < 1800) watchJob(recent.id, false);
  } catch { /* the panel stays empty */ }
}

function watchJob(id, live) {
  job.id = id;
  job.watching = live;
  job.data = null;
  clearTimeout(job.timer);
  pollJob();
}

async function pollJob() {
  const id = job.id;
  let data;
  try { data = await api(`/api/jobs/${id}`); } catch (err) {
    if (id !== job.id) return;
    if (err.status === 404) { $('job').hidden = true; job.id = null; renderBusy(false); return; }
    job.timer = setTimeout(pollJob, 3000);
    return;
  }
  if (id !== job.id) return;
  const before = job.data ? job.data.status : null;
  job.data = data;
  renderJob(data);
  const active = data.status === 'running' || data.status === 'queued';
  renderBusy(active);
  if (active) { job.timer = setTimeout(pollJob, 1000); return; }
  if (job.watching && before !== data.status) {
    job.watching = false;
    if (data.status === 'done' && data.model_id) {
      try {
        await ctx.refreshModels();
        const cur = ctx.current();
        await ctx.openModel(data.model_id, { keepCamera: !!(cur && cur.id === data.model_id) });
        toast(data.warning ? `El modelo falló a mitad; «${data.model_name}» guarda lo que había.` : `Listo: «${data.model_name}» está abierto en el editor.`, data.warning ? 'err' : 'ok', 5000);
      } catch (err) { fail(err); }
    } else if (data.status === 'failed') {
      toast('La generación ha fallado. Mira el detalle en Generar.', 'err');
    } else if (data.status === 'cancelled' && data.model_id) {
      await ctx.refreshModels();
      toast(`Cancelado. Se guardó lo que había en «${data.model_name}».`);
    }
  }
}

function renderBusy(active) {
  $('btn-generate').disabled = active;
  $('btn-generate').textContent = active ? 'Generando…' : 'Generar con DeepSeek';
  const tab = document.querySelector('.tab[data-tab="gen"]');
  const badge = tab.querySelector('.badge');
  if (active && !badge) tab.append(el('span', { class: 'badge', title: 'Generando' }));
  if (!active && badge) badge.remove();
}

function fmtElapsed(s) {
  s = Math.max(0, Math.round(s));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s`;
}

function renderJob(d) {
  const box = $('job');
  box.hidden = false;
  const logBox = box.querySelector('.job-log');
  const stick = !logBox || logBox.scrollTop + logBox.clientHeight >= logBox.scrollHeight - 8;
  const active = d.status === 'running' || d.status === 'queued';
  const elapsed = ((d.finished || Date.now() / 1000) - d.created);
  const head = el('div', { class: 'job-head' },
    el('span', { class: 'pill', 'data-s': d.status, text: JOB_STATUS[d.status] || d.status }),
    el('span', { class: 'step', title: d.step, text: d.step || '' }),
    el('span', { class: 'time', text: fmtElapsed(elapsed) }),
    active ? el('button', { class: 'btn small danger', text: 'Cancelar', onclick: cancelJob }) : null,
    !active ? el('button', { class: 'btn small ghost', text: 'Ocultar', onclick: () => { box.hidden = true; } }) : null);
  const parts = [head];
  if (d.status === 'failed') {
    const p = d.params || {};
    const retry = p.references && p.references.length && p.use_model !== false
      ? el('button', { class: 'btn small', text: 'Guardar solo el modelo inicial',
        title: 'Repite la generación sin el modelo de lenguaje: solo el modelo de partida',
        onclick: () => startGeneration({ ...p, use_model: false }) })
      : null;
    parts.push(el('div', { class: 'job-error' }, el('b', { text: 'No se pudo terminar. ' }), d.error || 'Error desconocido.',
      el('div', {}, 'No se ha guardado ningún modelo.'), retry));
  } else if (d.status === 'done' && d.model_id) {
    parts.push(el('div', { class: 'job-done' }, 'Guardado como ', el('b', { text: `«${d.model_name}»` }),
      d.llm ? `, respondió ${d.llm}` : ', sin modelo de lenguaje', ', ',
      el('a', { href: '#', text: 'abrir', onclick: (e) => { e.preventDefault(); ctx.openModel(d.model_id).catch(fail); } })));
    if (d.warning) {
      parts.push(el('div', { class: 'job-error' }, el('b', { text: 'El modelo falló a mitad. ' }), d.warning,
        el('div', {}, 'Se guardó lo que había hasta ese momento.')));
    }
  }
  if (d.brief) {
    const det = el('details', { class: 'job-brief' }, el('summary', { text: d.params && d.params.method === 'scene' ? 'Plan de la escena' : 'Brief de diseño del modelo' }));
    det.append(el('pre', { text: d.brief, 'data-hoard-links': 'on' }));
    parts.push(det);
  }
  const deg = (v) => (v === null || v === undefined ? '' : `${Math.round(v)}°`);
  if ((d.sprites || []).some((s) => s.poses)) {
    parts.push(el('div', { class: 'job-extra', text: 'Vistas: ' + d.sprites.map((s) => `${s.role}${s.poses ? ` + ${s.poses} poses` : ''}`).join(', ') }));
  }
  if ((d.cameras || []).length) {
    parts.push(el('div', { class: 'job-extra', text: 'Cámaras calibradas: ' + d.cameras.map((c) => `${c.role} ${c.yaw !== null ? `giro ${deg(c.yaw)}, ` : ''}${deg(c.pitch)} de altura`).join(', ') }));
  }
  if ((d.parts || []).length) {
    parts.push(el('div', { class: 'job-extra', text: 'Objetos: ' + d.parts.map((p) => `${p.name}${p.count ? ` (${nf.format(p.count)} voxels)` : ' (pendiente)'}${p.placements.length > 1 ? ` ×${p.placements.length}` : ''}`).join(', ') }));
  }
  const log = el('div', { class: 'job-log' }, ...(d.log || []).map((l) =>
    el('div', {}, el('time', { text: new Date(l.t * 1000).toLocaleTimeString('es-ES') }), l.text)));
  parts.push(log);
  const rounds = el('div', { class: 'rounds' });
  for (const r of d.rounds || []) {
    const img = r.render
      ? el('img', { src: `/renders/${r.render}`, alt: `Ronda ${r.round}`, loading: 'lazy', onclick: () => showRender(r) })
      : el('div', { class: 'noimg', text: 'vacío' });
    const isStart = r.round === 0;
    const title = isStart ? (d.params && d.params.method === 'scene' ? 'Plan de la escena' : `Inicio (${START_LABEL[(r.notes || '').replace('inicio: ', '')] || r.notes})`)
      : `${r.part && r.part !== 'escena' ? `${r.part} · ` : ''}Ronda ${r.round}`;
    const actions = r.snapshot ? el('div', { class: 'round-actions' },
      el('a', { class: 'btn small', href: `#/round/${d.id}/${r.round}`, text: 'Ver en 3D',
        title: 'Abre esta ronda en el editor (vista previa, sin guardar)' }),
      el('button', { type: 'button', class: 'btn small', text: 'Guardar como modelo', title: 'Guarda esta ronda como un modelo nuevo',
        onclick: async () => {
          try {
            const res = await api(`/api/jobs/${d.id}/rounds/${r.round}/save`, { method: 'POST', body: {} });
            await ctx.refreshModels();
            await ctx.openModel(res.id);
            toast(`Guardada como «${res.name}».`, 'ok');
          } catch (err) { fail(err); }
        } })) : null;
    rounds.append(el('div', { class: 'round' }, img,
      el('div', {},
        el('div', { class: 'round-title', text: title }),
        el('div', { class: 'round-meta', text: `${nf.format(r.count)} voxels${isStart ? '' : `, ${r.applied} operaciones`}${r.size ? ` · ${r.size.join('×')}` : ''}` }),
        r.match !== undefined ? el('div', { class: 'round-meta', text: `Coincidencia con los sprites: ${r.match.toFixed(2)} (${(r.views || []).map((v) => `${v.role} ${v.iou.toFixed(2)}`).join(', ')})` }) : null,
        r.parts_render ? el('img', { class: 'sprite-cmp', src: `/renders/${r.parts_render}`, alt: 'El sprite lateral y sus partes', loading: 'lazy',
          onclick: () => showRender({ ...r, render: r.parts_render }) }) : null,
        r.sprite_render ? el('img', { class: 'sprite-cmp', src: `/renders/${r.sprite_render}`, alt: 'Sprites frente al modelo', loading: 'lazy',
          onclick: () => showRender({ ...r, render: r.sprite_render }) }) : null,
        !isStart && r.notes ? el('div', { class: 'round-notes', text: r.notes }) : null,
        r.check ? el('div', { class: 'round-notes', text: checkText(r.check) }) : null,
        r.errors && r.errors.length ? el('ul', { class: 'round-errors' }, ...r.errors.map((e) => el('li', { text: e }))) : null,
        actions)));
  }
  if ((d.rounds || []).length) parts.push(rounds);
  box.replaceChildren(...parts);
  if (stick) log.scrollTop = log.scrollHeight;
}

async function cancelJob() {
  if (!job.id) return;
  try { await api(`/api/jobs/${job.id}/cancel`, { method: 'POST' }); toast('Cancelando…'); } catch (err) { fail(err); }
}

function showRender(r) {
  modal({ title: r.round === 0 ? 'Modelo de partida' : `Ronda ${r.round}`, wide: true,
    body: [el('img', { class: 'big-render', src: `/renders/${r.render}`, alt: '' }), r.notes ? el('p', { text: r.notes }) : null] });
}

// ================================================================= export
let previewAddress = '';

function initExport() {
  for (const b of document.querySelectorAll('[data-export]')) b.addEventListener('click', () => doExport(b.dataset.export, b));
  $('btn-spin').addEventListener('click', (e) => doExport('spin', e.currentTarget));
  $('export-img').addEventListener('error', () => {
    $('export-img').hidden = true;
    $('export-error').hidden = false;
    previewAddress = '';
  });
  $('export-img').addEventListener('load', () => {
    $('export-img').hidden = false;
    $('export-error').hidden = true;
  });
}

function contentBounds() {
  const ed = ctx.editor;
  const [sx, sy] = ed.size;
  const lo = [Infinity, Infinity, Infinity], hi = [-1, -1, -1];
  const g = ed.grid;
  for (let i = 0; i < g.length; i++) {
    if (!g[i]) continue;
    const x = i % sx, y = Math.floor(i / sx) % sy, z = Math.floor(i / (sx * sy));
    if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z;
    if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z;
  }
  return hi[0] < 0 ? null : [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
}

const fmtNum = (v) => new Intl.NumberFormat('es-ES', { maximumFractionDigits: 2 }).format(v);

function refreshExport(force) {
  if (!force && !paneVisible('export')) return;
  const m = ctx.current();
  if (!m || m.preview) return;
  const empty = ctx.editor.count === 0;
  for (const b of document.querySelectorAll('[data-export], #btn-spin')) b.disabled = empty;
  $('export-empty').hidden = !empty;
  const url = empty ? '' : `/api/models/${m.id}/render.png?view=sheet&t=${m.updated}`;
  if (url !== previewAddress) {
    previewAddress = url;
    const image = $('export-img');
    image.hidden = true;
    $('export-error').hidden = true;
    if (url) image.src = url;
    else image.removeAttribute('src');
  }
  const s = ctx.settings() || {};
  const ext = contentBounds();
  const mm = s.voxel_mm || 2, gm = s.glb_voxel_size || 0.1;
  $('stl-info').textContent = ext
    ? `.stl · ${fmtNum(mm)} mm por voxel → ${ext.map((v) => fmtNum(v * mm)).join(' × ')} mm`
    : `.stl · ${fmtNum(mm)} mm por voxel`;
  $('glb-info').textContent = ext
    ? `.glb · ${fmtNum(gm)} m por voxel → ${ext.map((v) => fmtNum(v * gm)).join(' × ')} m`
    : `.glb · ${fmtNum(gm)} m por voxel`;
}

async function doExport(fmt, btn) {
  const m = ctx.current();
  if (!m) return;
  if (m.preview) { toast('Es una vista previa: guárdala como modelo para exportarla.', 'err'); return; }
  btn.disabled = true;
  if (fmt === 'spin') toast('Preparando la animación (unos segundos)…');
  try {
    await ctx.flushSave();
    let url = `/api/models/${m.id}/export/${fmt}`;
    if (fmt === 'png') url += `?view=${$('png-view').value}`;
    if (fmt === 'spin') url = `/api/models/${m.id}/spin/${$('spin-format').value}?frames=${$('spin-frames').value}`;
    // ask first so an error comes back as a message instead of a broken download
    const head = await fetch(url, { method: 'GET' });
    if (!head.ok) {
      let msg = `Error ${head.status}`;
      try { const j = await head.json(); msg = j.error || msg; } catch { /* not JSON */ }
      throw new Error(msg);
    }
    const blob = await head.blob();
    const cd = head.headers.get('Content-Disposition') || '';
    const match = /filename\*=UTF-8''([^;]+)/i.exec(cd);
    const filename = match ? decodeURIComponent(match[1]) : `${m.name}.${fmt === 'sprites' ? 'png' : fmt}`;
    const obj = URL.createObjectURL(blob);
    const a = el('a', { href: obj, download: filename });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(obj), 10000);
    toast(`Descargado: ${filename} (${fmtNum(blob.size / 1024)} KB)`, 'ok');
  } catch (err) { fail(err); }
  btn.disabled = false;
}

// ================================================================= settings
let settingsDirty = false;

function initSettings() {
  const form = $('settings-form');
  form.addEventListener('input', () => { settingsDirty = true; });
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const f = form.elements;
    const body = {
      max_side: +f.max_side.value, colors: +f.colors.value, review_rounds: +f.review_rounds.value, effort: f.effort.value,
      max_tokens: +f.max_tokens.value, thinking_tokens: +f.thinking_tokens.value, timeout_s: +f.timeout_s.value,
      method: f.method.value, agent_steps: +f.agent_steps.value, agent_minutes: +f.agent_minutes.value, code_size: +f.code_size.value, program_timeout_s: +f.program_timeout_s.value,
      sprite_pitch: +f.sprite_pitch.value, sprite_side_pitch: +f.sprite_side_pitch.value,
      sprite_calibrate: f.sprite_calibrate.checked, review_render: f.review_render.value,
      scene_steps: +f.scene_steps.value, scene_objects: +f.scene_objects.value,
      scene_size: [+f.scene_size_x.value, +f.scene_size_y.value, +f.scene_size_z.value],
      auto_paint: f.auto_paint.checked, paint_sides: f.paint_sides.checked, parallel_jobs: +f.parallel_jobs.value, llm_url: f.llm_url.value.trim(), llm_model: f.llm_model.value.trim(),
      voxel_mm: +f.voxel_mm.value, glb_voxel_size: +f.glb_voxel_size.value,
      new_size: [+f.new_size_x.value, +f.new_size_y.value, +f.new_size_z.value],
    };
    try {
      const s = await api('/api/settings', { method: 'POST', body });
      ctx.setSettings(s);
      settingsDirty = false;
      fillSettings(s, true);
      await ctx.loadStatus();
      refreshExport();
      toast('Ajustes guardados.', 'ok');
    } catch (err) { fail(err); }
  });
  $('settings-reset').addEventListener('click', () => { settingsDirty = false; fillSettings(ctx.settings(), false); });
}

// `defaults`: also put the reading/generation values into the Generar form
function fillSettings(s, defaults) {
  if (!s) return;
  if (!settingsDirty) {
    const f = $('settings-form').elements;
    for (const k of ['max_side', 'colors', 'review_rounds', 'effort', 'max_tokens', 'thinking_tokens', 'parallel_jobs', 'method', 'agent_steps', 'agent_minutes', 'code_size', 'program_timeout_s', 'sprite_pitch', 'sprite_side_pitch', 'timeout_s', 'llm_url', 'llm_model', 'voxel_mm', 'glb_voxel_size', 'review_render', 'scene_steps', 'scene_objects']) {
      if (f[k] && s[k] !== undefined) f[k].value = s[k];
    }
    if (f.sprite_calibrate) f.sprite_calibrate.checked = s.sprite_calibrate !== false;
    const [sx, sy, sz] = s.scene_size || [128, 64, 128];
    f.scene_size_x.value = sx; f.scene_size_y.value = sy; f.scene_size_z.value = sz;
    if (f.auto_paint) f.auto_paint.checked = s.auto_paint !== false;
    if (f.paint_sides) f.paint_sides.checked = !!s.paint_sides;
    const [x, y, z] = s.new_size || [32, 32, 32];
    f.new_size_x.value = x; f.new_size_y.value = y; f.new_size_z.value = z;
  }
  if (defaults) {
    $('gen-size').value = Math.max(8, Math.min(96, s.max_side));
    $('gen-colors').value = s.colors;
    $('gen-rounds').value = s.review_rounds;
    $('gen-effort').value = s.effort;
    // the form stays on automatic (sprites with a side view by parts) unless the settings ask for another method
  if (s.method && s.method !== 'agent') $('gen-method').value = s.method;
    if (['code', 'agent'].includes(s.method) && s.code_size) $('gen-size').value = Math.max(8, Math.min(128, s.code_size));
    $('gen-calibrate').checked = s.sprite_calibrate !== false;
    syncMethod();
  }
}

// ================================================================= drop anywhere
function initGlobalDrop() {
  const veil = $('dropveil');
  let depth = 0;
  const hasFiles = (e) => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; depth++; veil.hidden = false; });
  window.addEventListener('dragleave', () => { depth = Math.max(0, depth - 1); if (!depth) veil.hidden = true; });
  window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('drop', async (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0; veil.hidden = true;
    const files = [...e.dataTransfer.files];
    const vox = files.filter((f) => /\.(vox|schem)$/i.test(f.name));
    const pics = files.filter((f) => !/\.(vox|schem)$/i.test(f.name));
    for (const f of vox) await ctx.importVox(f);
    if (pics.length) { ctx.showTab('refs'); await uploadReferences(pics); }
  });
}

