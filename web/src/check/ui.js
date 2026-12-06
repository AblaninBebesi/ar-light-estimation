export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function errStr(e) {
  if (!e) return null;
  if (typeof e === 'string') return e;
  return `${e.name ?? 'Error'}: ${e.message ?? String(e)}`;
}

export function round(x, d = 3) {
  if (typeof x !== 'number' || !Number.isFinite(x)) return x;
  const k = 10 ** d;
  return Math.round(x * k) / k;
}

/** Создать элемент: h('td', { className: 'ok' }, 'текст', otherNode). Текст вставляется как текст, не как HTML. */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  Object.assign(el, props);
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : String(c));
  }
  return el;
}

/** Отметка да/нет/предупреждение. */
export function mark(state, text) {
  const cls = state === true ? 'ok' : state === false ? 'bad' : 'warn';
  const sign = state === true ? '✓' : state === false ? '✗' : '!';
  return h('span', { className: cls }, `${sign} ${text ?? (state === true ? 'да' : state === false ? 'нет' : '')}`);
}

/** Таблица «параметр — значение». rows: [label, value] — value: строка, число или Node. */
export function kvTable(rows) {
  return h(
    'table',
    {},
    rows.map(([k, v]) => h('tr', {}, h('th', {}, k), h('td', {}, v instanceof Node ? v : String(v ?? '—')))),
  );
}

/** Таблица с заголовками. */
export function dataTable(headers, rows) {
  return h(
    'table',
    {},
    h('tr', {}, headers.map((x) => h('th', {}, x))),
    rows.map((r) => h('tr', {}, r.map((v) => h('td', {}, v instanceof Node ? v : String(v ?? '—'))))),
  );
}

export function detailsJson(title, obj) {
  return h('details', {}, h('summary', {}, title), h('pre', { className: 'log' }, JSON.stringify(obj, null, 2)));
}

export function rangeStr(r, scale = 1, unit = '') {
  if (!r || typeof r !== 'object') return '—';
  const f = (x) => round(x * scale, 3);
  const step = r.step ? `, шаг ${f(r.step)}` : '';
  return `${f(r.min)} … ${f(r.max)}${unit}${step}`;
}
