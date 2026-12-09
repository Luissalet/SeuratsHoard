import { $, api, el, fail } from './ui.js';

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

export function mountStudio() {
  $('btn-import').before(el('button', { id: 'btn-compose', class: 'btn small',
    onclick: () => compose().catch(fail) }, tr('Componer', 'Compose')));
}
