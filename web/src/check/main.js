import { runCameraTests } from './camera.js';
import { checkEnvironment } from './env.js';
import { record, report, reportJson, sendReport, setSnapshot } from './report.js';
import { runSensorTest } from './sensors.js';
import { dataTable, detailsJson, errStr, h, kvTable, mark, rangeStr, round } from './ui.js';
import { runXrTest } from './xr.js';

const $ = (id) => document.getElementById(id);
const buttons = ['btn-camera', 'btn-xr', 'btn-sensors'].map($);
const setBusy = (busy) => buttons.forEach((b) => (b.disabled = busy));

// ---------- 1. окружение ----------

function renderEnv(env) {
  const w = env.webgl2 ?? {};
  $('env-result').replaceChildren(
    kvTable([
      ['Защищённый контекст (нужен для WebXR и камеры)', mark(env.secureContext)],
      ['WebXR', mark(env.webxr.available)],
      [
        'Режим immersive-ar',
        typeof env.webxr['immersive-ar'] === 'string'
          ? mark(false, env.webxr['immersive-ar'])
          : mark(env.webxr['immersive-ar'] === true),
      ],
      ['WebGL2', w.ok ? mark(true, w.renderer) : mark(false)],
      ['Рендер в float-текстуры (для HDR-панорамы)', mark(!!w.colorBufferFloat)],
      ['Максимальный размер текстуры', w.maxTextureSize ?? '—'],
      ['WebGPU', mark(env.webgpu.available)],
      ['getUserMedia', mark(env.getUserMedia)],
      ['ImageCapture', mark(env.imageCapture)],
      ['RelativeOrientationSensor', mark(env.sensorsApi.RelativeOrientationSensor)],
      ['Экран', `${env.screen.width}×${env.screen.height}, DPR ${env.screen.devicePixelRatio}, ${env.screen.orientation ?? ''}`],
      ['Ядер / память', `${env.hardwareConcurrency ?? '—'} / ${env.deviceMemoryGb ?? '—'} ГБ`],
      ['Браузер', env.userAgent],
    ]),
    detailsJson('Подробности', env),
  );
}

// ---------- 2. камера ----------

function stateOf(test) {
  if (!test || test.skipped) return undefined;
  return test.state;
}

function renderCamera(cam) {
  const root = $('camera-result');
  if (cam.error && !cam.capabilities) {
    root.replaceChildren(mark(false, `Ошибка: ${cam.error}`));
    return;
  }
  const c = cam.capabilities ?? {};
  const evTests = Array.isArray(cam.evTests) ? cam.evTests : [];
  const et = cam.exposureTimeTest ?? {};
  const wb = cam.whiteBalanceTest ?? {};

  const rows = [
    ['Камера', cam.label ?? '—'],
    ['Режимы экспозиции', c.exposureMode?.join(', ') ?? 'не сообщаются'],
    ['Выдержка (exposureTime)', c.exposureTime ? rangeStr(c.exposureTime, 0.1, ' мс') : mark(false)],
    ['Компенсация экспозиции', c.exposureCompensation ? rangeStr(c.exposureCompensation, 1, ' EV') : mark(false)],
    ['ISO', c.iso ? rangeStr(c.iso) : mark(false)],
    ['Баланс белого', c.whiteBalanceMode?.join(', ') ?? 'не сообщается'],
    ['Цветовая температура', c.colorTemperature ? rangeStr(c.colorTemperature, 1, ' K') : mark(false)],
    ['Фокус', c.focusMode?.join(', ') ?? 'не сообщается'],
    ['Разрешение видео', `до ${c.width?.max ?? '—'}×${c.height?.max ?? '—'}, ${round(c.frameRate?.max, 1) ?? '—'} к/с`],
  ];
  for (const t of evTests) {
    rows.push([`Компенсация EV при режиме «${t.lockMode}»`, mark(t.state, t.verdict)]);
  }
  if (!evTests.length) rows.push(['Компенсация EV', cam.evTests?.skipped ?? '—']);
  rows.push(['Ручная выдержка', et.skipped ? mark(false, et.skipped) : mark(stateOf(et), et.verdict)]);
  rows.push(['Ручной баланс белого', wb.skipped ? mark(false, wb.skipped) : mark(stateOf(wb), wb.verdict)]);
  if (cam.error) rows.push(['Ошибка', mark(false, cam.error)]);

  const parts = [kvTable(rows)];
  for (const t of evTests) {
    parts.push(
      h('h3', {}, `EV-тест, режим «${t.lockMode}»`),
      dataTable(
        ['EV', 'ожидали', 'намерили', 'пикселей', 'режим', 'пересвет'],
        t.rows.map((r) => [r.ev, `×${r.expected}`, r.measured == null ? '—' : `×${r.measured}`, r.pixels, r.settingsMode ?? '—', r.clippedFrac]),
      ),
    );
  }
  if (et.rows) {
    parts.push(
      h('h3', {}, 'Тест ручной выдержки'),
      dataTable(
        ['выдержка, мс', 'в настройках', 'ISO', 'ожидали', 'намерили', 'пикселей'],
        et.rows.map((r) => [r.exposureMs, r.settingsExposureTime != null ? round(r.settingsExposureTime / 10, 2) : '—', r.settingsIso ?? '—', `×${r.expected}`, r.measured == null ? '—' : `×${r.measured}`, r.pixels]),
      ),
    );
  }
  if (wb.rows) {
    parts.push(
      h('h3', {}, 'Тест баланса белого'),
      dataTable(['K', 'в настройках', 'R/B'], wb.rows.map((r) => [r.colorTemperature, r.settingsTemperature ?? '—', r.redToBlue])),
    );
  }
  parts.push(detailsJson('Подробности', cam));
  root.replaceChildren(...parts);
}

// ---------- 3. WebXR ----------

function renderXr(xr) {
  const root = $('xr-result');
  if (!xr.enabledFeatures && xr.error) {
    root.replaceChildren(
      kvTable([
        ['AR-сессия', mark(false, xr.error)],
        ['Ошибки запроса', xr.requestErrors.join('\n') || '—'],
      ]),
      detailsJson('Подробности', xr),
    );
    return;
  }
  const f = Array.isArray(xr.enabledFeatures) ? xr.enabledFeatures : [];
  const has = (name) => (Array.isArray(xr.enabledFeatures) ? f.includes(name) : undefined);
  const st = xr.stats ?? {};
  const cam = xr.camera;
  const rows = [
    ['AR-сессия', mark(true, `запущена (${xr.requestConfig})`)],
    ['Включённые функции', Array.isArray(xr.enabledFeatures) ? f.join(', ') : String(xr.enabledFeatures)],
    ['Система координат', xr.referenceSpace],
    [
      'camera-access (кадры камеры)',
      cam
        ? mark(st.blackSnapshots === 0, `${cam.width}×${cam.height}, обзор ${cam.fovDeg.h}°×${cam.fovDeg.v}°${st.blackSnapshots ? `, чёрных миниатюр ${st.blackSnapshots}/${st.snapshots}` : ''}`)
        : mark(has('camera-access') ?? false, xr.cameraError ?? 'кадров не было'),
    ],
    ['Внутренние параметры', cam ? `fx ${cam.intrinsics.fx}, fy ${cam.intrinsics.fy}, cx ${cam.intrinsics.cx}, cy ${cam.intrinsics.cy}` : '—'],
    ['Миниатюра правильная, когда', cam ? (cam.flipYChosen ? 'перевёрнута по вертикали после readPixels' : 'без переворота') : '—'],
    ['Сверка проекций (должно быть ≈ 0)', xr.marker ? `${st.projectionMaxDiffPx} пикс.` : 'точка не ставилась'],
    ['light-estimation (свет ARCore)', mark(st.lightFrames > 0, xr.light ? `направление ${xr.light.direction.join(', ')}` : xr.lightProbeError ?? 'нет данных')],
    ['Карта отражений ARCore', mark(!!xr.reflectionCubeMap, xr.reflectionCubeMap ? 'есть' : xr.reflectionCubeMapError ?? 'нет')],
    ['hit-test', mark(st.hitFrames > 0, `${st.hitFrames} кадров с попаданием`)],
    ['plane-detection', has('plane-detection') === false ? mark(false) : mark(st.planesMax > 0, xr.planes ? `до ${st.planesMax} плоскостей, гориз. на y = ${xr.planes.horizontalY.join(', ') || '—'}` : 'плоскостей нет')],
    ['depth-sensing', xr.depth?.usage ? mark(st.depthFrames > 0, `${xr.depth.usage}, ${xr.depth.format}${xr.depthSample ? `, ${xr.depthSample.width}×${xr.depthSample.height}` : ''}`) : mark(false, 'не включена')],
    ['dom-overlay', mark(!!xr.domOverlay, xr.domOverlay ?? 'нет')],
    ['Частота кадров', `${st.fps ?? '—'} к/с за ${st.seconds ?? 0} с`],
  ];
  const ru = xr.ruler;
  if (ru?.pairs?.length) {
    const err = Math.abs(ru.meanRatio - 1);
    rows.push([
      'Масштаб ARCore (рулетка)',
      mark(err < 0.05 ? true : err < 0.15 ? null : false, `${ru.pairs.length} пар по ${ru.realDistance} м, ARCore / рулетка = ×${ru.meanRatio}`),
    ]);
  }
  if (ru?.floorY != null) rows.push(['Пол в local-floor', `y = ${ru.floorY} м (должно быть ≈ 0)`]);
  if (ru?.cameraHeightAboveFloor) {
    const c = ru.cameraHeightAboveFloor;
    rows.push(['Камера над полом', `от ${c.min} до ${c.max} м, медиана ${c.median} м`]);
  }
  if (xr.requestErrors?.length) rows.push(['Ошибки запроса', xr.requestErrors.join('\n')]);
  if (xr.error) rows.push(['Ошибка', mark(false, xr.error)]);
  const parts = [kvTable(rows)];
  if (ru?.pairs?.length) {
    parts.push(
      h('h3', {}, 'Измерения рулеткой'),
      dataTable(
        ['пара', 'ARCore, м', 'по горизонтали, м', 'перепад высоты, м', 'к рулетке'],
        ru.pairs.map((p) => [p.n, p.distance, p.horizontal, p.dy, `×${p.ratio}`]),
      ),
    );
  }
  parts.push(detailsJson('Подробности', xr));
  root.replaceChildren(...parts);
}

// ---------- 4. датчики ----------

function renderSensors(s) {
  const row = (name, r) => [name, r.error ? mark(false, r.error) : mark(r.readings > 0, `${r.hz} Гц`)];
  $('sensors-result').replaceChildren(
    kvTable([
      ['Разрешения', Object.entries(s.permissions).map(([k, v]) => `${k}: ${v}`).join(', ')],
      row('RelativeOrientationSensor', s.relativeOrientation),
      row('AbsoluteOrientationSensor', s.absoluteOrientation),
      ['deviceorientation', mark(s.deviceOrientationEvent.events > 0, `${s.deviceOrientationEvent.hz} Гц`)],
    ]),
    detailsJson('Подробности', s),
  );
}

// ---------- обработчики ----------

$('btn-camera').addEventListener('click', async () => {
  setBusy(true);
  const logEl = $('camera-log');
  logEl.textContent = '';
  const log = (line) => {
    logEl.textContent += `${line}\n`;
    logEl.scrollTop = logEl.scrollHeight;
  };
  try {
    record('camera', await runCameraTests({ video: $('cam-video'), log }));
  } catch (e) {
    record('camera', { error: errStr(e) });
  }
  renderCamera(report.camera);
  setBusy(false);
  await sendReport();
});

$('btn-xr').addEventListener('click', async () => {
  setBusy(true);
  const live = $('xr-live');
  try {
    const { result, snapshot } = await runXrTest({
      overlay: {
        root: $('xr-overlay'),
        thumb: $('xr-thumb'),
        marks: $('xr-marks'),
        btnMark: $('xr-mark'),
        btnFlip: $('xr-flip'),
        btnEnd: $('xr-end'),
        btnReset: $('xr-reset'),
        reticle: $('xr-reticle'),
      },
      realDistance: Math.max(0.01, parseFloat($('ruler-real').value) || 1),
      onLive: (text) => (live.textContent = text),
    });
    const n = record('xr', result);
    setSnapshot(`xr-camera-${n}`, snapshot);
  } catch (e) {
    record('xr', { error: errStr(e), requestErrors: [] });
  }
  renderXr(report.xr);
  setBusy(false);
  await sendReport();
});

$('btn-sensors').addEventListener('click', async () => {
  setBusy(true);
  try {
    record('sensors', await runSensorTest());
    renderSensors(report.sensors);
  } catch (e) {
    record('sensors', { error: errStr(e) });
    $('sensors-result').replaceChildren(mark(false, report.sensors.error));
  }
  setBusy(false);
  await sendReport();
});

$('btn-send').addEventListener('click', () => sendReport());
$('btn-copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(reportJson());
    $('btn-copy').textContent = 'Скопировано';
  } catch (e) {
    $('btn-copy').textContent = `Не удалось: ${e.message}`;
  }
  setTimeout(() => ($('btn-copy').textContent = 'Скопировать JSON'), 2000);
});

// ---------- старт ----------

(async () => {
  try {
    report.env = await checkEnvironment();
    renderEnv(report.env);
  } catch (e) {
    report.env = { error: errStr(e) };
    $('env-result').replaceChildren(mark(false, report.env.error));
  }
  await sendReport();
})();
