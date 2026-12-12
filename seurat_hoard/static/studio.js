import { $, api, el, fail } from './ui.js';
import { openSequence } from './sequence.js';

const tr = (es, en) => document.documentElement.lang.startsWith('en') ? en : es;
const field = (label, input) => el('label', { class: 'field' }, el('span', { text: label }), input);

function studioDialog(title, fields, action, run) {
  const close = el('button', { type: 'button', class: 'btn' }, tr('Cerrar', 'Close'));
  const submit = el('button', { type: 'submit', class: 'btn primary' }, action);
  const status = el('p', { role: 'status', hidden: true });
  const form = el('form', { class: 'dlg-form' }, el('h2', { text: title }),
    el('div', { class: 'dlg-body' }, fields, status), el('div', { class: 'dlg-actions' }, close, submit));
  const dialog = el('dialog', { class: 'dialog', 'aria-label': title }, form);
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => dialog.remove());
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    submit.disabled = true;
    close.disabled = true;
    status.hidden = false;
    status.textContent = tr('Procesando…', 'Working…');
    try {
      await run();
      dialog.close();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      submit.disabled = false;
      close.disabled = false;
    }
  });
  document.body.append(dialog);
  dialog.showModal();
}

async function compose() {
  const { state, flushSave, openModel } = window.seurat;
  const { models } = await api('/api/models');
  if (!models.length) {
    studioDialog(tr('Componer modelos', 'Compose models'), el('p', {},
      tr('Crea un modelo en el editor para empezar.', 'Create a model in the editor to get started.')),
      tr('Aceptar', 'Done'), async () => {});
    return;
  }
  const base = el('select', {}, models.map((model) => el('option', { value: model.id, text: model.name })));
  const piece = base.cloneNode(true);
  if (state.model?.id) base.value = state.model.id;
  piece.value = models.find((model) => model.id !== base.value)?.id || base.value;
  const name = el('input', { type: 'text', placeholder: tr('Nombre opcional', 'Optional name') });
  const offset = ['X', 'Y', 'Z'].map((axis) => ({
    axis, input: el('input', { type: 'number', step: '1', value: '0' }),
  }));
  const turn = el('select', {}, [0, 90, 180, 270].map((angle) => el('option', { value: angle, text: angle + '°' })));
  studioDialog(tr('Componer modelos', 'Compose models'), [
    field(tr('Modelo base', 'Base model'), base),
    field(tr('Modelo añadido', 'Added model'), piece),
    el('div', { class: 'grid2' }, offset.map(({ axis, input }) =>
      field(tr('Desplazamiento ', 'Offset ') + axis, input)), field(tr('Giro sobre Y', 'Turn around Y'), turn)),
    field(tr('Nombre del resultado', 'Result name'), name),
  ], tr('Crear composición', 'Create composition'), async () => {
    await flushSave();
    if (state.saveError) throw Error(tr('Guarda el modelo antes de componer.', 'Save the model before composing.'));
    const model = await api('/api/studio/compose', {
      method: 'POST',
      body: { base_id: base.value, piece_id: piece.value, offset: offset.map(({ input }) => Number(input.value)),
        turn: Number(turn.value), name: name.value },
    });
    await openModel(model.id);
  });
}

async function exportPoses() {
  const { state, flushSave } = window.seurat;
  const { models } = await api('/api/models');
  if (!models.length) return;
  const frames = el('div');
  const choices = models.map(({ id, name }) => el('option', { value: id, text: name }));
  const addFrame = (id) => {
    const select = el('select', { 'aria-label': tr('Modelo del fotograma', 'Frame model') },
      choices.map((option) => option.cloneNode(true)));
    if (id) select.value = id;
    const row = el('div', { class: 'grid2' }, field(tr('Modelo del fotograma', 'Frame model'), select));
    row.append(el('button', { type: 'button', class: 'btn small', onclick: () => row.remove() },
      tr('Quitar', 'Remove')));
    frames.append(row);
  };
  addFrame(state.model?.id);
  const next = models.find(({ id }) => id !== state.model?.id);
  if (next) addFrame(next.id);
  const views = [['front', 'Frente', 'Front'], ['left', 'Izquierda', 'Left'], ['back', 'Detrás', 'Back'],
    ['right', 'Derecha', 'Right'], ['top', 'Arriba', 'Top']];
  const view = el('select', {}, views.map(([value, es, en]) => el('option', { value, text: tr(es, en) })));
  const add = el('button', { type: 'button', class: 'btn small', onclick: () => addFrame() },
    tr('Añadir fotograma', 'Add frame'));
  studioDialog(tr('Tira de poses', 'Pose strip'), [field(tr('Vista', 'View'), view), frames, add],
    tr('Descargar PNG', 'Download PNG'), async () => {
      const modelIds = Array.from(frames.querySelectorAll('select'), (select) => select.value);
      if (!modelIds.length) throw Error(tr('Añade al menos un fotograma.', 'Add at least one frame.'));
      await flushSave();
      if (state.saveError) throw Error(tr('Guarda el modelo antes de exportar.', 'Save the model before exporting.'));
      const response = await fetch('/api/studio/pose-strip', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_ids: modelIds, view: view.value }) });
      if (!response.ok) throw Error((await response.json()).error);
      const url = URL.createObjectURL(await response.blob());
      const link = el('a', { href: url, download: 'poses.png' });
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
}

function transformModel() {
  const { state, flushSave, openModel } = window.seurat;
  const id = state.model?.id;
  if (!id) return;
  const actions = [
    ['rotate_left', 'Girar 90° a la izquierda', 'Turn 90° left'],
    ['rotate_right', 'Girar 90° a la derecha', 'Turn 90° right'],
    ['trim', 'Recortar márgenes vacíos', 'Trim empty margins'],
  ];
  const operation = el('select', {}, actions.map(([value, es, en]) => el('option', { value, text: tr(es, en) })));
  studioDialog(tr('Transformar modelo', 'Transform model'), field(tr('Operación', 'Operation'), operation),
    tr('Aplicar', 'Apply'), async () => {
      await flushSave();
      if (state.saveError) throw Error(tr('Guarda el modelo antes de transformar.', 'Save the model before transforming.'));
      await api('/api/studio/transform', { method: 'POST', body: { model_id: id, operation: operation.value } });
      await openModel(id);
    });
}

export function mountStudio() {
  $('btn-import').before(el('button', { id: 'btn-compose', class: 'btn small',
    onclick: () => compose().catch(fail) }, tr('Componer', 'Compose')));
  $('btn-import').before(el('button', { id: 'btn-transform', class: 'btn small',
    onclick: transformModel }, tr('Transformar', 'Transform')));
  $('pane-export').append(el('button', { id: 'btn-pose-strip', class: 'btn',
    onclick: () => exportPoses().catch(fail) }, tr('Tira de poses PNG', 'PNG pose strip')));
  $('pane-export').append(el('button', { id: 'btn-pose-sequence', class: 'btn',
    onclick: () => openSequence().catch(fail) }, tr('Secuencia de poses', 'Pose sequence')));
}
