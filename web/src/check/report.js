const id = new Date().toISOString().replace(/[:.]/g, '-');

export const report = {
  id,
  createdAt: new Date().toISOString(),
  page: location.href,
  env: null,
  camera: null,
  xr: null,
  sensors: null,
  // все прогоны тестов по порядку; в полях выше — только последний
  runs: [],
};

/** Запомнить результат прогона: последний — в report[type], все — в report.runs. */
export function record(type, result) {
  report[type] = result;
  report.runs.push({ type, n: report.runs.filter((r) => r.type === type).length + 1, at: new Date().toISOString(), result });
  return report.runs.filter((r) => r.type === type).length;
}

const snapshots = {};

export function setSnapshot(name, dataUrl) {
  if (dataUrl) snapshots[name] = dataUrl;
}

function setStatus(text, cls) {
  const el = document.getElementById('report-status');
  el.textContent = text;
  el.className = cls ?? 'muted';
}

export function reportJson() {
  return JSON.stringify(report, null, 2);
}

export async function sendReport() {
  document.getElementById('report-json').textContent = reportJson();
  try {
    const res = await fetch('/api/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...report, snapshots }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const { file } = await res.json();
    setStatus(`Отчёт сохранён на ПК: data/device-reports/${file}`, 'ok');
  } catch (e) {
    setStatus(`Не удалось отправить отчёт (${e.message}). Его можно скопировать кнопкой внизу.`, 'bad');
  }
}
