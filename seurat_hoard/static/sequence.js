import { api, el } from './ui.js';

const tr = (es, en) => document.documentElement.lang.startsWith('en') ? en : es;
const field = (label, input) => el('label', { class: 'field' }, el('span', { text: label }), input);
const number = (value, min, max) => el('input', { type: 'number', required: true, step: 1, value, min, max });
const button = (text, onclick) => el('button', { type: 'button', class: 'btn small', onclick }, text);

function download(name, href) {
  const link = el('a', { href, download: name });
  document.body.append(link);
  link.click();
  link.remove();
}

export async function openSequence() {
  const { state, flushSave } = window.seurat;
  await flushSave();
  if (state.saveError) throw Error(tr('Guarda el modelo antes de exportar.', 'Save the model before exporting.'));
  const { models } = await api('/api/models');
  if (!models.length) throw Error(tr('Crea un modelo en el editor.', 'Create a model in the editor.'));
  const initial = models.find(m => m.id === state.model?.id) || models[0];
  const next = models.find(m => m.id !== initial.id && m.count);
  const side = Math.max(32, ...initial.size, ...(next?.size || []));
  const width = number(side, 1, 256);
  const height = number(side, 1, 256);
  const scale = number(Math.min(4, Math.floor(256 / side)), 1, 8);
  const view = el('select', {}, [['front', 'Frente', 'Front'], ['left', 'Izquierda', 'Left'],
    ['back', 'Detrás', 'Back'], ['right', 'Derecha', 'Right']].map(([value, es, en]) =>
    el('option', { value, text: tr(es, en) })));
  const list = el('div', { class: 'sequence-list' });
  const canvas = el('canvas', { width: 128, height: 128, role: 'img', 'aria-label': 'Pose' });
  const label = el('span');
  const status = el('p', { role: 'status' });
  const play = button('', () => timer ? pause() : animate());
  const png = button('PNG', () => download('poses.png', image.src));
  const json = button('JSON', () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(manifest, null, 2)], { type: 'application/json' }));
    download('poses.json', url);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  const rows = [];
  let manifest, image, timer, active = 0;

  function pause() {
    clearTimeout(timer);
    timer = null;
    play.textContent = tr('Reproducir', 'Play');
  }

  function show(i) {
    active = i;
    const [w, h] = manifest.cell_px;
    const pose = manifest.sequence.frames[i];
    canvas.width = w;
    canvas.height = h;
    canvas.getContext('2d').drawImage(image, i * w, 0, w, h, 0, 0, w, h);
    label.textContent = (i + 1) + ' / ' + rows.length + ' · ' + pose.duration_ms + ' ms';
    rows.forEach((row, j) => row.inspect.setAttribute('aria-pressed', String(i === j)));
  }

  function animate() {
    play.textContent = tr('Pausar', 'Pause');
    timer = setTimeout(() => {
      show((active + 1) % rows.length);
      animate();
    }, manifest.sequence.frames[active].duration_ms);
  }

  function invalidate() {
    pause();
    png.disabled = json.disabled = play.disabled = true;
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    label.textContent = '';
    status.textContent = tr('Actualiza para comprobar los cambios.', 'Update to check your changes.');
    rows.forEach(row => {
      row.inspect.disabled = row.align.hidden = true;
      row.inspect.removeAttribute('aria-pressed');
      row.note.textContent = '';
    });
  }

  function addPose({ model_id, duration_ms = 150, anchor_x, anchor_y = 0 }) {
    const model = el('select', {}, models.map(m => el('option', { value: m.id, text: m.name })));
    model.value = model_id;
    const ms = number(duration_ms, 20, 60000);
    const x = number(anchor_x ?? 0, -256, 512);
    const y = number(anchor_y, -256, 512);
    const centre = () => {
      const size = models.find(m => m.id === model.value).size;
      x.value = Math.floor(size[['left', 'right'].includes(view.value) ? 2 : 0] / 2);
    };
    if (anchor_x == null) centre();
    model.addEventListener('change', () => { centre(); y.value = 0; });
    const read = () => ({ model_id: model.value, duration_ms: ms.valueAsNumber,
      anchor_x: x.valueAsNumber, anchor_y: y.valueAsNumber });
    const note = el('span');
    const inspect = button('', () => { pause(); show(rows.indexOf(row)); });
    const align = button(tr('Apoyar', 'Align'), () => {
      [x.value, y.value] = manifest.cells[rows.indexOf(row)].contact_anchor;
      invalidate();
      form.requestSubmit();
    });
    const remove = button(tr('Quitar', 'Remove'), () => {
      rows.splice(rows.indexOf(row), 1);
      node.remove();
      renumber();
      invalidate();
    });
    const node = el('div', { class: 'sequence-row' },
      el('div', { class: 'sequence-name' }, inspect, el('div', { class: 'field' }, model), remove),
      el('div', { class: 'size-row' }, field(tr('Ancla X', 'Anchor X'), x), field(tr('Ancla Y', 'Anchor Y'), y),
        field(tr('Tiempo (ms)', 'Time (ms)'), ms)),
      el('div', { class: 'sequence-note' }, note, align));
    const row = { read, node, note, inspect, align, remove, model };
    rows.push(row);
    list.append(node);
    renumber();
  }

  function renumber() {
    add.disabled = rows.length >= 32;
    rows.forEach((row, i) => {
      row.inspect.textContent = String(i + 1);
      row.model.setAttribute('aria-label', tr('Modelo ', 'Model ') + (i + 1));
      row.remove.disabled = rows.length === 1;
    });
  }

  function restore(recipe) {
    if (recipe.frames.some(p => !models.some(m => m.id === p.model_id))) {
      throw Error(tr('Falta un modelo de la secuencia.', 'A sequence model is missing.'));
    }
    width.value = recipe.width ?? 32;
    height.value = recipe.height ?? 32;
    scale.value = recipe.scale ?? 4;
    view.value = recipe.view ?? 'front';
    list.replaceChildren();
    rows.length = active = 0;
    recipe.frames.forEach(addPose);
    invalidate();
  }

  async function render(file) {
    invalidate();
    controls.disabled = submit.disabled = true;
    status.textContent = tr('Preparando poses…', 'Rendering poses…');
    try {
      let body;
      if (file) {
        if (file.size > 65536) throw Error(tr('El JSON supera 64 KiB.', 'JSON exceeds 64 KiB.'));
        const saved = JSON.parse(await file.text());
        if (saved?.schema !== 'seurat.sequence.v1' || !saved.sequence) {
          throw Error(tr('Se necesita el JSON de una secuencia.', 'Choose a sequence JSON file.'));
        }
        body = saved.sequence;
      } else {
        body = { width: width.valueAsNumber, height: height.valueAsNumber, scale: scale.valueAsNumber,
          view: view.value, frames: rows.map(row => row.read()) };
      }
      const response = await fetch('/api/studio/pose-sequence', { method: 'POST',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const result = await response.json();
      if (!response.ok) {
        // A saved model may have grown since export. Keep the validated timings editable.
        if (file && ['empty', 'clipped'].includes(result.reason)) restore(body);
        const warnings = {
          clipped: tr('Se recortaría la pose ' + result.frame + '. Ajusta el ancla o amplía la celda.', result.error),
          empty: tr('La pose ' + result.frame + ' está vacía.', result.error),
          too_big: tr('Reduce la escala o divide la secuencia en dos.', result.error),
          not_found: tr('Falta un modelo de la secuencia.', result.error),
        };
        throw Error(warnings[result.reason || result.code] || (file ?
          tr('Comprueba el formato del JSON.', 'Check the JSON format.') : result.error));
      }
      image = new Image();
      image.src = 'data:image/png;base64,' + result._image.data;
      await image.decode();
      manifest = result.manifest;
      if (file) restore(manifest.sequence);
      rows.forEach((row, i) => {
        const { jump, support_offset: offset, opaque } = manifest.cells[i];
        row.inspect.disabled = false;
        row.align.hidden = !offset.some(Boolean);
        const info = [];
        if (jump.some(Boolean)) info.push(tr('Salto', 'Jump') + ' ΔX ' + jump[0] + ' · ΔY ' + jump[1]);
        if (opaque) info.push(tr('Sin transparencia', 'No transparency'));
        row.note.textContent = info.join(' · ');
      });
      show(Math.min(active, rows.length - 1));
      play.disabled = rows.length < 2;
      png.disabled = json.disabled = false;
      const jumps = manifest.cells.filter(c => c.jump.some(Boolean)).length;
      status.textContent = manifest.cell_px.join(' × ') + ' px · ' + manifest.duration_ms + ' ms · ' +
        tr('Saltos de apoyo en bucle', 'Support jumps in loop') + ' ' + jumps;
    } catch (error) {
      status.textContent = error instanceof SyntaxError && file ?
        tr('No se puede leer el JSON.', 'Cannot read this JSON.') : error.message;
    } finally {
      controls.disabled = submit.disabled = false;
    }
  }

  const add = button(tr('Añadir pose', 'Add pose'), () => {
    if (!form.reportValidity()) return;
    addPose(rows.at(-1).read());
    invalidate();
    rows.at(-1).model.focus();
  });
  const file = el('input', { type: 'file', accept: '.json,application/json', hidden: true, onchange: () => {
    if (file.files.length) render(file.files[0]);
    file.value = '';
  } });
  const controls = el('fieldset', { class: 'sequence-controls', oninput: invalidate },
    el('div', { class: 'sequence-options' }, field(tr('Vista', 'View'), view),
      field(tr('Ancho', 'Width'), width), field(tr('Alto', 'Height'), height), field(tr('px / vóxel', 'px / voxel'), scale)),
    el('p', {}, tr('Anclas en vóxeles desde abajo a la izquierda. Apoyar centra la fila inferior visible.',
      'Anchors in voxels from bottom left. Align centres the lowest visible row.')),
    list, el('div', { class: 'sequence-tools' }, add, button(tr('Abrir JSON', 'Open JSON'), () => file.click()), file));
  const submit = el('button', { type: 'submit', class: 'btn primary' }, tr('Actualizar', 'Update'));
  const close = button(tr('Cerrar', 'Close'), () => dialog.close());
  const title = tr('Secuencia de poses', 'Pose sequence');
  const form = el('form', { class: 'dlg-form', onsubmit: event => { event.preventDefault(); render(); } },
    el('h2', { text: title }), el('div', { class: 'dlg-body sequence-body' },
      el('div', { class: 'sequence-player' }, el('div', { class: 'sequence-stage checker' }, canvas),
        el('div', { class: 'sequence-tools' }, play, label)), controls),
    status, el('div', { class: 'dlg-actions' }, close, png, json, submit));
  const dialog = el('dialog', { class: 'dialog wide sequence', 'aria-label': title, onclose: () => {
    pause();
    dialog.remove();
  } }, form);
  addPose({ model_id: initial.id });
  if (next) addPose({ model_id: next.id });
  document.body.append(dialog);
  dialog.showModal();
  render();
}
