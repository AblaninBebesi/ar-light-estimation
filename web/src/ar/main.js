// Этап 6: всё в одной AR-сессии — съёмка → обработка на ПК (cv/pipeline/run.py) → болванки при найденном свете.
// Свет посчитан в системе координат съёмки; в той же сессии ARCore её почти сохраняет (дрейф и скачки ловит
// сверка кадра с панорамой, exposure.js). Режим «Из библиотеки» (cv/pipeline/library.py, data/library.json)
// открывает сохранённую панораму в новой сессии: снимающий встаёт на точку съёмки («Я на месте съёмки»), а поворот
// находит та же сверка. Варианты освещения одного места совмещены между собой (δ к опорному) — переключаются на лету.
import * as THREE from 'three';
import { ARCORE_UNITS_PER_METER } from '../device.js';
import { createCameraReader, rowsToImageData } from '../xr/camera-reader.js';
import { Uploader } from '../capture/uploader.js';
import { Capturer, CAPTURE_CFG } from './capturer.js';
import { PanoramaMatcher } from './exposure.js';
import { Viewer, envFromSimpleLight, loadChair, loadResults, simpleLights } from './viewer.js';

const $ = (id) => document.getElementById(id);

function stamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}_${p(d.getHours())}-${p(d.getMinutes())}`;
}
const sanitize = (s) => s.trim().replace(/\s+/g, '-').replace(/[^\p{L}\p{N}_-]/gu, '').slice(0, 40);

function showResult(lines, cls = '') {
  $('result').replaceChildren(...[].concat(lines).map((t) => Object.assign(document.createElement('div'), { className: cls, textContent: t })));
}

// --- библиотека на стартовой странице ---
let library = { places: [] };
async function loadLibrary() {
  library = await fetch('/api/library', { cache: 'no-store' }).then((r) => r.json()).catch(() => ({ places: [] }));
  const opt = (value, text) => Object.assign(document.createElement('option'), { value, textContent: text });
  $('places-list').replaceChildren(...library.places.map((p) => opt(p.id, p.name)));
  $('lib-place').replaceChildren(...library.places.map((p) => opt(p.id, `${p.name} — вариантов: ${p.variants.length}`)));
  fillLibVariants();
}
function fillLibVariants() {
  const place = library.places.find((p) => p.id === $('lib-place').value);
  $('lib-variant').replaceChildren(...(place?.variants ?? []).map((v) => Object.assign(document.createElement('option'), { value: v.session, textContent: v.label })));
  $('lib-hint').textContent = place ? `Точка съёмки: ${place.spot_hint || 'не описана — та же, где снимали'}` : 'Библиотека пуста: снимите место с галочкой «Сохранить в библиотеку».';
  $('btn-lib').disabled = !place;
}
$('lib-place').onchange = fillLibVariants;
loadLibrary();

/** Условия освещения новой съёмки (для библиотеки): метки и подпись. */
function variantInfo() {
  const t = $('tag-time'), w = $('tag-weather'), l = $('tag-lamps');
  const txt = (sel) => sel.options[sel.selectedIndex].textContent;
  const tags = { time: t.value, lamps: l.value, ...(w.value ? { weather: w.value } : {}) };
  const label = $('tag-label').value.trim() || [txt(t), w.value ? txt(w) : null, `лампы ${txt(l)}`].filter(Boolean).join(', ');
  return { tags, label };
}

async function startAR() {
  // requestSession — первым await: нужна активация пользователем
  return navigator.xr.requestSession('immersive-ar', {
    requiredFeatures: ['camera-access', 'hit-test', 'local-floor'],
    optionalFeatures: ['light-estimation', 'dom-overlay', 'plane-detection'],
    domOverlay: { root: $('overlay') },
  });
}

function setLines(el, lines) {
  el.replaceChildren(...lines.map(([text, cls]) => Object.assign(document.createElement('div'), { textContent: text, className: cls })));
}

$('btn-start').addEventListener('click', async () => {
  const room = (sanitize($('room').value) || 'komnata').toLowerCase(); // место: «Balkon» и «balkon» — одно
  const ceiling = Math.min(5, Math.max(2, parseFloat($('ceiling').value) || 2.7));
  const id = `${stamp()}_${room}`;
  const save = $('save-lib').checked ? variantInfo() : null;
  let session;
  try {
    session = await startAR();
  } catch (e) {
    showResult(`Не удалось запустить AR: ${e.name}: ${e.message}`, 'bad');
    return;
  }
  $('btn-start').disabled = true;
  try {
    await run(session, { id, room, ceiling, save });
  } catch (e) {
    showResult(`Ошибка: ${e.name}: ${e.message}`, 'bad');
    session.end().catch(() => {});
  }
  $('btn-start').disabled = false;
});

$('btn-lib').addEventListener('click', async () => {
  const place = library.places.find((p) => p.id === $('lib-place').value);
  if (!place) return;
  const reg = $('lib-variant').value;
  let session;
  try {
    session = await startAR();
  } catch (e) {
    showResult(`Не удалось запустить AR: ${e.name}: ${e.message}`, 'bad');
    return;
  }
  $('btn-lib').disabled = true;
  try {
    await run(session, { id: `${stamp()}_${place.id}_lib`, room: place.id, lib: { place, reg } });
  } catch (e) {
    showResult(`Ошибка: ${e.name}: ${e.message}`, 'bad');
    session.end().catch(() => {});
  }
  $('btn-lib').disabled = false;
});

$('btn-nn-start').addEventListener('click', async () => {
  let session;
  try {
    session = await startAR();
  } catch (e) {
    showResult(`Не удалось запустить AR: ${e.name}: ${e.message}`, 'bad');
    return;
  }
  $('btn-nn-start').disabled = true;
  try {
    await run(session, { id: `${stamp()}_nn`, room: 'nn', nn: true });
  } catch (e) {
    showResult(`Ошибка: ${e.name}: ${e.message}`, 'bad');
    session.end().catch(() => {});
  }
  $('btn-nn-start').disabled = false;
});

async function run(session, { id, room, ceiling = 2.7, save = null, lib = null, nn = false }) {
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.domElement.style.display = 'none';
  document.body.appendChild(renderer.domElement);
  renderer.xr.enabled = true;
  renderer.xr.setReferenceSpaceType('local-floor');
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.LinearToneMapping; // как у камеры: умножить на экспозицию и обрезать
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  await renderer.xr.setSession(session);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(70, window.innerWidth / window.innerHeight, 0.01, 50);
  const gl = renderer.getContext();
  const glBinding = new XRWebGLBinding(session, gl);
  const reader = createCameraReader(gl);
  renderer.resetState();
  const viewerSpace = await session.requestReferenceSpace('viewer');
  const hitSource = await session.requestHitTestSource({ space: viewerSpace }).catch(() => null);
  let lightProbe = null;
  try {
    lightProbe = await session.requestLightProbe();
  } catch {
    // без оценки ARCore сила ламп будет по полу или нижней границе
  }
  const enabledFeatures = session.enabledFeatures ? Array.from(session.enabledFeatures) : null;

  const uploader = new Uploader();
  const meta = { id, room, startedAt: new Date().toISOString(), userAgent: navigator.userAgent,
    arcoreUnitsPerMeter: ARCORE_UNITS_PER_METER, ceilingHeightM: ceiling, config: CAPTURE_CFG, app: 'ar.html',
    // режим библиотеки: папка сессии — только для журнала просмотра
    ...(lib ? { library: { place: lib.place.id, registerVariant: lib.reg } } : {}),
    ...(nn ? { nn: true } : {}) };
  showResult('Подключаюсь к серверу…');
  await uploader.start(id, meta);
  const capturer = new Capturer({ glBinding, reader, uploader });

  const overlay = $('overlay');
  overlay.classList.add('active');
  overlay.addEventListener('beforexrselect', (e) => {
    if (e.target.closest('button')) e.preventDefault(); // нажатия кнопок — не «касание сцены»
  });
  const covCtx = $('cov').getContext('2d');
  let phase = 'capture';
  let viewer = null;
  let matcher = null;
  let lastHitPose = null;
  let lastUiT = -1e9;
  let lastExpT = -1e9;
  let lastLogT = -1e9;
  let match = null; // последний результат сверки кадра с панорамой
  let logN = 0;
  let noPose = 0; // кадров просмотра без позы (ARCore потерял отслеживание)
  const resets = { capture: 0, view: 0 };
  // Скачки системы координат ARCore без события reset: на балконе (2026-11-28_18-31) за время обработки она
  // молча сдвинулась на 4,3 м, и свет уехал вместе с ней. Следим за позой и после съёмки.
  const coord = { jumps: 0, lastJumpM: 0, lastPos: null, lastPosT: 0, checked: false, anchored: false, shiftM: 0, reason: '', needAnchor: false };
  // Библиотека: место, вариант для привязки (по нему сверка с камерой) и показываемый вариант.
  // ψ_показ = ψ_привязка + δ_привязка − δ_показ; экспозиция — как у камеры с автоэкспозицией, «перешедшей»
  // от освещения варианта привязки к показываемому (отношение их экспозиций панорам, display_exposure).
  const libState = { place: null, regId: null, dispId: null, dOff: 0, expOff: 0, regExp: 1, regHeight: null };
  const deltaOf = (sid) => libState.place?.variants.find((v) => v.session === sid)?.yaw_to_ref_deg ?? 0;
  const fillVariantSel = () => {
    if (!libState.place) return;
    $('variant-sel').replaceChildren(...libState.place.variants.map((v) => Object.assign(document.createElement('option'),
      { value: v.session, textContent: v.label + (v.session === libState.regId ? ' — привязка' : '')
        + (v.reliable === false ? ' (совмещение ненадёжно)' : '') })));
    $('variant-sel').value = libState.dispId;
    $('variant-row').hidden = false;
  };
  async function showVariant(sid) {
    const res = await loadResults(`/data/sessions/${encodeURIComponent(sid)}/out`);
    viewer.setLights(res);
    libState.dispId = sid;
    libState.dOff = deltaOf(libState.regId) - deltaOf(sid);
    libState.expOff = Math.log2((res.lights.display_exposure || 1) / libState.regExp);
    viewer.setAlignment(matcher.yawDeg + libState.dOff, viewer.liveCenter);
    if (matcher.log2Gain != null) viewer.setExposure(matcher.log2Gain + libState.expOff);
  }
  $('variant-sel').onchange = () => showVariant($('variant-sel').value).catch((e) => { $('warning').textContent = `Вариант не загрузился: ${e.message}`; });

  /** Считать, что снимающий сейчас стоит на месте съёмки: перенести туда систему панорамы и заново искать курс. */
  const anchorHere = (reason) => {
    if (!viewer || !matcher || !coord.lastPos) return;
    const p = new THREE.Vector3().fromArray(coord.lastPos);
    // библиотека: пол у local-floor на нуле, высоту точки съёмки берём из съёмки (планшет держат по-разному)
    if (lib && libState.regHeight != null) p.y = libState.regHeight;
    coord.shiftM = p.distanceTo(viewer.liveCenter) / viewer.k;
    // Повторное нажатие там же (ближе 0,4 м) — только уточнить точку: накопленные по сторонам кривые остаются
    // верны. Иначе каждое нажатие «на всякий случай» сбрасывало уже найденный поворот (2026-11-29_19-51_komnata_lib).
    const same = coord.anchored && !coord.needAnchor && coord.pressPos
      && Math.hypot(coord.lastPos[0] - coord.pressPos[0], coord.lastPos[2] - coord.pressPos[2]) / viewer.k < 0.4;
    viewer.setAlignment(viewer.yawDeg, p);
    matcher.setCenter(coord.lastPos); // параллакс считаем от того, где снимающий стоит сейчас
    if (!same) matcher.reset(); // курс мог «уехать» вместе с координатами — ищем заново, по сторонам
    coord.presses = (coord.presses ?? 0) + 1;
    Object.assign(coord, { anchored: true, reason: same ? `${coord.reason} (точка уточнена)` : reason, needAnchor: false, pressPos: [...coord.lastPos] });
  };
  const thumbCanvas = document.createElement('canvas');
  // ARCore может перезапустить систему координат после потери отслеживания — свет тогда «уедет»
  renderer.xr.getReferenceSpace()?.addEventListener('reset', () => {
    if (phase === 'view' || phase === 'processing' || phase === 'upload') {
      resets.view++;
      matcher?.reset();
    } else resets.capture++;
  });
  showResult(lib ? `Библиотека: ${lib.place.name}` : 'Идёт съёмка…');

  $('btn-pause').onclick = () => {
    capturer.capturing = !capturer.capturing;
    $('btn-pause').textContent = capturer.capturing ? 'Пауза' : 'Продолжить';
  };

  $('btn-done').onclick = async () => {
    if (phase !== 'capture') return;
    phase = 'upload';
    capturer.capturing = false;
    $('cap-panel').hidden = true;
    $('reticle').hidden = true;
    $('warning').textContent = '';
    $('proc-panel').hidden = false;
    $('proc-title').textContent = 'Отправляю кадры на ПК…';
    try {
      await uploader.finish(capturer.sessionJson(meta, 'local-floor', enabledFeatures));
      phase = 'processing';
      $('proc-title').textContent = 'Обработка на ПК…';
      await fetch(`/api/process?id=${encodeURIComponent(id)}&ceiling=${ceiling}`, { method: 'POST' });
      const st = await pollProcessing(id);
      if (st.state !== 'done') throw new Error(`обработка завершилась с ошибкой:\n${st.lines.slice(-6).join('\n')}`);
      $('proc-title').textContent = 'Загружаю результат…';
      const res = await loadResults(`/data/sessions/${encodeURIComponent(id)}/out`);
      viewer = new Viewer(renderer, scene, res);
      matcher = new PanoramaMatcher(res.radiance, 256, 128,
        { initialYawDeg: res.arcoreYawDeg, center: res.liveCenterXr, k: res.lights.units_per_meter ?? 1 });
      // дрейф курса ARCore за съёмку и где снимающий стоял к её концу — дальше уточняет сверка с камерой
      viewer.setAlignment(res.arcoreYawDeg, new THREE.Vector3().fromArray(res.liveCenterXr));
      if (resets.view) matcher.reset(); // сброс случился, пока шла обработка
      Object.assign(libState, { regId: id, dispId: id, regExp: res.lights.display_exposure || 1 });
      phase = 'view';
      $('proc-panel').hidden = true;
      $('view-panel').hidden = false;
      if (save) saveToLibrary(); // в фоне: совмещение с другими вариантами места занимает секунды
    } catch (e) {
      phase = 'error';
      $('proc-title').textContent = 'Не получилось';
      $('proc-stage').textContent = e.message;
    }
  };

  async function saveToLibrary() {
    $('warning').textContent = 'Сохраняю в библиотеку…';
    const known = library.places.find((p) => p.id === room);
    const r = await fetch('/api/library/add', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ place: room, name: known?.name ?? room, session: id, label: save.label, tags: save.tags }) })
      .then((x) => x.json()).catch((e) => ({ ok: false, lines: [String(e)] }));
    if (!r.ok) {
      $('warning').textContent = `В библиотеку не сохранилось: ${(r.lines || []).slice(-1)[0] ?? ''}`;
      return;
    }
    await loadLibrary();
    libState.place = library.places.find((p) => p.id === room) ?? null;
    $('warning').textContent = libState.place ? `Сохранено: «${libState.place.name}», вариантов ${libState.place.variants.length} — можно переключать освещение` : '';
    fillVariantSel();
  }

  // --- режим «Нейросеть»: свет по одному кадру; модель — на видеокарте ноутбука (nn/lightnet/serve.py) ---
  // Ответ — уже в мире ARCore (курс камеры известен из позы) и в единицах кадра: экспозиция рендера — 1.
  // Сглаживаем (35 % нового за ответ), чтобы свет не дрожал; окружение для зеркальных — раз в 2 с.
  const nnState = { sm: null, inflight: false, lastT: -1e9, lastEnvT: -1e9, lastLogT: -1e9, frozen: false, rtt: 0, ms: 0, n: 0,
    portrait: false, err: '', skip: '', lastHash: null };
  const toB64 = (u8) => {
    let s = '';
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  };
  const lum = (E) => 0.2126 * E[0] + 0.7152 * E[1] + 0.0722 * E[2];
  function nnSmooth(p) {
    if (!nnState.sm) {
      nnState.sm = { sh9: p.sh9.map((r) => [...r]), dir: [...p.dir], E: [...p.E] };
      return;
    }
    const a = 0.35;
    const s = nnState.sm;
    s.sh9 = s.sh9.map((r, i) => r.map((x, c) => x + a * (p.sh9[i][c] - x)));
    const d = s.dir.map((x, i) => x + a * (p.dir[i] - x));
    const n = Math.hypot(...d) || 1;
    s.dir = d.map((x) => x / n);
    const lg = (x) => Math.log(Math.max(x, 1e-6));
    s.E = s.E.map((x, c) => Math.exp(lg(x) + a * (lg(p.E[c]) - lg(x))));
  }
  function nnFrame(t, frame, refSpace, hitPose) {
    if (nnState.inflight || nnState.frozen || t - nnState.lastT < 400) return;
    const view = frame.getViewerPose(refSpace)?.views[0];
    if (!view?.camera) return;
    nnState.portrait = view.camera.height > view.camera.width;
    if (nnState.portrait) return; // модель училась на горизонтальных кадрах 16:10
    nnState.lastT = t;
    const img = reader.read(glBinding.getCameraImage(view.camera), 192, 120);
    renderer.resetState();
    const rgb = new Uint8Array(192 * 120 * 3);
    for (let row = 0; row < 120; row++) { // readPixels: строки снизу вверх → сверху вниз, RGBA → RGB
      const src = (119 - row) * 192 * 4, dst = row * 192 * 3;
      for (let x = 0; x < 192; x++) {
        rgb[dst + 3 * x] = img.pixels[src + 4 * x];
        rgb[dst + 3 * x + 1] = img.pixels[src + 4 * x + 1];
        rgb[dst + 3 * x + 2] = img.pixels[src + 4 * x + 2];
      }
    }
    // Пропускаем кадры, по которым судить не о чем (журнал первого запуска, 04.12): самый первый кадр AR —
    // чёрный (камера ещё не готова), и он задавал начало сглаживания; а однажды кадр и поза застыли на 13 с —
    // один и тот же кадр модель зря получала 30 раз.
    let hi = 0, hash = 0;
    for (let i = 0; i < rgb.length; i += 7) {
      if (rgb[i] > hi) hi = rgb[i];
      hash = (hash * 31 + rgb[i]) | 0;
    }
    if (hi < 12) { nnState.skip = 'dark'; return; }
    if (hash === nnState.lastHash) { nnState.skip = 'stale'; return; }
    nnState.lastHash = hash;
    nnState.skip = '';
    const m = view.transform.matrix;
    const f = [-m[8], -m[9], -m[10]]; // куда смотрит камера
    const angles = { heading: Math.atan2(f[0], -f[2]), pitch: Math.asin(Math.max(-1, Math.min(1, f[1]))), roll: Math.atan2(m[1], m[5]) };
    const cam = new THREE.Vector3(m[12], m[13], m[14]);
    const floorY = hitPose ? hitPose.transform.position.y : cam.y - 1.3 * viewer.k;
    nnState.inflight = true;
    const t0 = performance.now();
    fetch('/api/nn/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ w: 192, h: 120, img: toB64(rgb), ...angles }) })
      .then((r) => r.json())
      .then((p) => {
        if (p.error) throw new Error(p.error);
        nnState.rtt = performance.now() - t0;
        nnState.ms = p.ms;
        nnState.n++;
        nnState.err = '';
        nnSmooth(p);
        const s = nnState.sm;
        viewer.res.lights.floor_y_xr = floorY;
        viewer.updateSimpleLight(s.sh9, s.dir, s.E, cam);
        if (performance.now() - nnState.lastEnvT > 2000) {
          nnState.lastEnvT = performance.now();
          viewer.setReflectionFrom(envFromSimpleLight(s.sh9, s.dir, s.E));
        }
        if (t - nnState.lastLogT > 2000) { // журнал: кадр, поза, ответ модели — для разбора на ПК
          nnState.lastLogT = t;
          thumbCanvas.width = img.w;
          thumbCanvas.height = img.h;
          thumbCanvas.getContext('2d').putImageData(rowsToImageData(img), 0, 0);
          const rec = { n: ++logN, t: Math.round(t), mode: viewer.mode, pose: Array.from(m), proj: Array.from(view.projectionMatrix),
            w: img.w, h: img.h, nn: { ...p, rtt: Math.round(nnState.rtt), smoothed: s }, ...angles,
            thumb: thumbCanvas.toDataURL('image/jpeg', 0.85) };
          fetch(`/api/session/viewlog?id=${encodeURIComponent(id)}`, { method: 'POST', body: JSON.stringify(rec) }).catch(() => {});
        }
      })
      .catch((e) => { nnState.err = e.message; })
      .finally(() => { nnState.inflight = false; });
  }
  const nnLines = (hitPose) => {
    const s = nnState.sm;
    const el = s ? Math.round((Math.asin(Math.max(-1, Math.min(1, s.dir[1]))) * 180) / Math.PI) : null;
    return [
      `Нейросеть по одному кадру: ${nnState.n ? `ответ ${Math.round(nnState.rtt)} мс (модель ${nnState.ms} мс), предсказаний ${nnState.n}` : 'жду первый ответ…'}`
        + (nnState.frozen ? ' · свет заморожен' : ''),
      s ? `Главный свет: высота ${el}°, освещённость ${lum(s.E).toFixed(2)}; фон ${lum(viewer.res.lights.ambient.irradiance_up_rgb).toFixed(2)} (единицы кадра)` : '',
      nnState.err ? `Ошибка: ${nnState.err}` : '',
      nnState.skip === 'dark' ? 'Кадр почти чёрный — модели не по чему судить, свет оставлен прежним' : '',
      nnState.skip === 'stale' ? 'Кадр камеры не меняется — свет оставлен прежним' : '',
      hitPose ? 'Коснитесь экрана — поставить болванки в белый круг' : 'Наведите на пол, чтобы появился белый круг',
      'Бирюзовый маркер — откуда, по мнению модели, светит главный источник',
    ].filter(Boolean);
  };
  $('btn-nn-freeze').onclick = () => {
    nnState.frozen = !nnState.frozen;
    $('btn-nn-freeze').textContent = nnState.frozen ? 'Разморозить свет' : 'Заморозить свет';
    $('btn-nn-freeze').classList.toggle('active', nnState.frozen);
  };
  if (nn) {
    phase = 'loading';
    $('cap-panel').hidden = true;
    $('reticle').hidden = true;
    const k = ARCORE_UNITS_PER_METER;
    const sh0 = Array.from({ length: 9 }, (_, i) => (i === 0 ? [0.5, 0.5, 0.5] : [0, 0, 0])); // ровный фон, пока нет ответа
    const L0 = simpleLights(sh0, [0, 1, 0], [0.2, 0.2, 0.2], [0, 1.3 * k, 0], 0, k);
    viewer = new Viewer(renderer, scene, { lights: L0, fullTex: envFromSimpleLight(sh0, [0, 1, 0], [0.2, 0.2, 0.2]), chair: await loadChair(), radiance: null });
    viewer.setExposure(0); // свет — в единицах кадра
    coord.checked = true;
    document.querySelector('[data-mode="ours"]').textContent = 'Нейросеть';
    $('btn-here').hidden = true;
    $('btn-nn-freeze').hidden = false;
    phase = 'view';
    $('view-panel').hidden = false;
  }

  // --- режим библиотеки: без съёмки, свет из сохранённой панорамы ---
  if (lib) {
    phase = 'loading';
    $('cap-panel').hidden = true;
    $('reticle').hidden = true;
    $('proc-panel').hidden = false;
    $('proc-title').textContent = 'Загружаю панораму из библиотеки…';
    const res = await loadResults(`/data/sessions/${encodeURIComponent(lib.reg)}/out`);
    viewer = new Viewer(renderer, scene, res);
    // точка съёмки в этой сессии неизвестна, поворот тоже — ждём «Я на месте съёмки» и взгляды по сторонам
    matcher = new PanoramaMatcher(res.radiance, 256, 128, { k: res.lights.units_per_meter ?? 1, awaitCenter: true });
    matcher.reset();
    viewer.setPending(true);
    coord.checked = true; // автоперенос «после съёмки» здесь не нужен
    Object.assign(libState, { place: lib.place, regId: lib.reg, dispId: lib.reg, regExp: res.lights.display_exposure || 1,
      regHeight: res.lights.center_xr[1] - res.lights.floor_y_xr });
    fillVariantSel();
    phase = 'view';
    $('proc-panel').hidden = true;
    $('view-panel').hidden = false;
  }

  for (const b of document.querySelectorAll('[data-mode]')) {
    b.onclick = () => {
      viewer?.setMode(b.dataset.mode);
      document.querySelectorAll('[data-mode]').forEach((x) => x.classList.toggle('active', x === b));
    };
  }
  $('btn-markers').onclick = () => {
    if (!viewer) return;
    viewer.markersVisible = !viewer.markersVisible;
    $('btn-markers').classList.toggle('active', viewer.markersVisible);
    viewer.applyMode();
  };
  $('btn-clear').onclick = () => viewer?.clear();
  $('btn-here').onclick = () => anchorHere('вручную');
  $('btn-exit').onclick = () => session.end();

  session.addEventListener('select', () => {
    if (phase === 'view' && viewer && lastHitPose) {
      // кресла — сиденьем к зрителю
      viewer.placeAt(new THREE.Matrix4().fromArray(lastHitPose.transform.matrix),
        new THREE.Vector3().setFromMatrixPosition(renderer.xr.getCamera().matrixWorld));
    }
  });

  const ended = new Promise((resolve) => session.addEventListener('end', resolve, { once: true }));

  renderer.setAnimationLoop((t, frame) => {
    if (!frame) return;
    const refSpace = renderer.xr.getReferenceSpace();
    let hitPose = null;
    if (hitSource) {
      const hits = frame.getHitTestResults(hitSource);
      hitPose = hits.length ? hits[0].getPose(refSpace) : null;
    }
    if (phase !== 'capture') {
      // за кадр человек с планшетом смещается на сантиметры: полметра за ≤ 1,5 с (или метр после пропуска) — скачок системы
      const vp = frame.getViewerPose(refSpace);
      if (vp) {
        const m = vp.transform.matrix;
        const p = [m[12], m[13], m[14]];
        if (coord.lastPos) {
          const d = Math.hypot(p[0] - coord.lastPos[0], p[1] - coord.lastPos[1], p[2] - coord.lastPos[2]) / ARCORE_UNITS_PER_METER;
          if ((t - coord.lastPosT < 1500 && d > 0.5) || d > 1.0) {
            coord.jumps++;
            coord.lastJumpM = d;
            if (phase === 'view') coord.needAnchor = true; // где сейчас снимающий — неизвестно, спросим
          }
        }
        coord.lastPos = p;
        coord.lastPosT = t;
      }
    }
    if (phase === 'capture') {
      $('reticle').classList.toggle('hit', !!hitPose);
      if (capturer.onFrame(t, frame, refSpace, { hitPose, lightProbe })) renderer.resetState();
      if (t - lastUiT > 200) {
        lastUiT = t;
        capturer.coverage.draw(covCtx);
        const { lines, warning } = capturer.statusLines();
        setLines($('status'), lines);
        $('warning').textContent = warning;
      }
    } else if (phase === 'view' && viewer) {
      lastHitPose = hitPose;
      viewer.updateReticle(hitPose);
      // Первая свежая поза просмотра (пока планшет лежал, отслеживания могло не быть — старая поза не годится).
      // Переносим свет сами, только если поза физически невозможна: камера ниже пола, выше 2,4 м или дальше 6 м
      // от места съёмки — так было на балконе (2026-11-28_18-31: на 1,9 м ниже пола). «Далеко» или «был пропуск»
      // бывает и просто потому, что снимающий отошёл, пока ARCore не отслеживал (2026-11-29_19-17: 1,3 м — шли
      // к месту для кресел, координаты при этом не сдвинулись), — тогда только просим нажать «Я на месте съёмки».
      if (!coord.checked && coord.lastPos && t - coord.lastPosT < 100) {
        coord.checked = true;
        const lc = viewer.liveCenter;
        const off = Math.hypot(coord.lastPos[0] - lc.x, coord.lastPos[2] - lc.z) / viewer.k;
        const dy = Math.abs(coord.lastPos[1] - lc.y) / viewer.k;
        const hFloor = (coord.lastPos[1] - viewer.res.lights.floor_y_xr) / viewer.k;
        if (hFloor < -0.15 || hFloor > 2.4 || off > 6) {
          anchorHere(`ARCore считает, что камера на ${hFloor.toFixed(1)} м над полом и в ${off.toFixed(1)} м от места съёмки`);
        } else if (coord.jumps > 0 || off > 1.0 || dy > 0.6) {
          coord.needAnchor = true;
        }
      }
      if (nn) nnFrame(t, frame, refSpace, hitPose);
      // 2–3 раза в секунду сравниваем маленький кадр камеры с панорамой: поправка курса и экспозиция
      else if (t - lastExpT > 400) {
        const view = frame.getViewerPose(refSpace)?.views[0];
        if (!view) noPose++;
        if (view?.camera) {
          lastExpT = t;
          const h = Math.round((96 * view.camera.height) / view.camera.width);
          const img = reader.read(glBinding.getCameraImage(view.camera), 96, h);
          renderer.resetState();
          const r = matcher.update(img, view);
          if (r) {
            match = r;
            viewer.setYaw(r.yawDeg + libState.dOff);
            viewer.setExposure(r.log2Gain + libState.expOff);
            // библиотека: свет показываем, когда точка задана и поворот найден по взглядам в разные стороны
            if (viewer.pending && coord.anchored && !r.needGlobal) viewer.setPending(false);
          }
          // журнал просмотра на ПК — раз в 2 с: поза, поворот, экспозиция и сам кадр (для разбора)
          if (t - lastLogT > 2000) {
            lastLogT = t;
            thumbCanvas.width = img.w;
            thumbCanvas.height = img.h;
            thumbCanvas.getContext('2d').putImageData(rowsToImageData(img), 0, 0);
            const rec = { n: ++logN, t: Math.round(t), mode: viewer.mode, pose: Array.from(view.transform.matrix),
              proj: Array.from(view.projectionMatrix), w: img.w, h: img.h, resets, noPose, ...(r ?? {}),
              variant: libState.dispId, registerVariant: libState.regId, // какой вариант освещения показан и по какому привязка
              coord: { jumps: coord.jumps, lastJumpM: coord.lastJumpM, anchored: coord.anchored, shiftM: coord.shiftM, presses: coord.presses ?? 0,
                reason: coord.reason, needAnchor: coord.needAnchor, liveCenter: viewer.liveCenter.toArray() },
              thumb: thumbCanvas.toDataURL('image/jpeg', 0.85) };
            fetch(`/api/session/viewlog?id=${encodeURIComponent(id)}`, { method: 'POST', body: JSON.stringify(rec) }).catch(() => {});
          }
        }
      }
      if (t - lastUiT > 300) {
        lastUiT = t;
        // Следующий шаг — крупно и с мигающей кнопкой: без привязки наш свет не включается, и это легко не заметить
        const step = nn ? (nnState.portrait ? 'Поверните планшет горизонтально: нейросеть училась на горизонтальных кадрах' : '')
          : lib && !coord.anchored ? 'Шаг 1 из 2: встаньте на точку съёмки и нажмите «Я на месте съёмки»'
          : lib && viewer.pending ? `Шаг 2 из 2: точка задана, кнопку больше не нажимайте. Медленно поводите планшетом по сторонам комнаты — ищу поворот (сторон ${match?.sectors ?? 0}, нужно 3+)`
            : coord.needAnchor ? 'Если свет не на месте — встаньте на точку съёмки и нажмите «Я на месте съёмки»' : '';
        $('btn-here').classList.toggle('attention', !!step);
        if (step || coord.stepShown) $('warning').textContent = step;
        $('warning').classList.toggle('step', !!step);
        coord.stepShown = !!step;
        const L = viewer.res.lights;
        const main = viewer.shadowCaster;
        const lines = [
          `Ламп: ${viewer.lamps.length}, окон: ${viewer.dirLights.length}` + (main
            ? ` · главный источник: ${main.position_xr ? 'лампа' : 'окно'}, ${main.cct_k} K, сила — ${methodName(main.intensity_method)}` +
              (main.position_xr ? `, положение — ${main.position_method === 'triangulation' ? 'триангуляция' : 'по потолку'}` : '')
            : ''),
          `Экспозиция камеры относительно панорамы: ${viewer.exposureLog2 >= 0 ? '+' : ''}${viewer.exposureLog2.toFixed(2)} ступ.`,
          ...(libState.place ? [`Библиотека: ${libState.place.name} — показан вариант «${libState.place.variants.find((v) => v.session === libState.dispId)?.label ?? libState.dispId}»`] : []),
          lib && !coord.anchored ? `Встаньте на точку съёмки (${lib.place.spot_hint || 'та же, где снимали'}) и нажмите «Я на месте съёмки»`
            : lib && viewer.pending ? `Ищу поворот: поводите планшетом по сторонам (сторон ${match?.sectors ?? 0}/12, нужно 3+) — пока свет «по умолчанию»`
              : alignLine(match, resets, coord),
          hitPose ? 'Коснитесь экрана — поставить болванки в белый круг' : 'Наведите на пол, чтобы появился белый круг',
          `Фон: E = ${L.ambient.irradiance_up_rgb.map((x) => x.toFixed(2)).join(' / ')}`,
        ];
        $('view-info').textContent = (nn ? nnLines(hitPose) : lines).join('\n');
      }
    }
    renderer.render(scene, camera);
  });

  await ended;
  renderer.setAnimationLoop(null);
  overlay.classList.remove('active');
  showResult([`Сессия завершена: data/sessions/${id}`, phase === 'view' ? 'Свет был найден и показан.' : `Остановлено на шаге «${phase}».`],
    phase === 'view' ? 'ok' : 'warn');
}

/** Строка о привязке к панораме: насколько повёрнут свет относительно курса ARCore и насколько это надёжно. */
function alignLine(r, resets, coord) {
  const anchor = coord.needAnchor
    ? '\nВозможно, ARCore сдвинул координаты (или вы отошли, пока он не отслеживал). Если свет не на месте — встаньте на место съёмки и нажмите «Я на месте съёмки»'
    : coord.anchored ? `\nСвет привязан к месту, где вы стояли (${coord.reason}; перенос ${coord.shiftM.toFixed(1)} м)` : '';
  if (!r) return `Привязка к панораме: жду кадр…${anchor}`;
  return alignCourse(r, resets) + anchor;
}

function alignCourse(r, resets) {
  const yaw = `${r.yawDeg >= 0 ? '+' : ''}${r.yawDeg.toFixed(1)}°`;
  let s;
  if (!r.near) {
    // панорама — вид из точки съёмки: отсюда стены видны под другими углами, сверять курс нельзя
    s = `Привязка к панораме: поправка курса ${yaw} (заморожена — до места съёмки ${r.offsetM.toFixed(1)} м по полу, ${r.heightOffsetM.toFixed(1)} м по высоте; уточняется в пределах 0,4 м)`;
  } else {
    const sure = r.match >= 0.5 ? 'совпадение хорошее' : r.match >= 0.3 ? 'совпадение слабое' : 'не совпадает — поправка не меняется';
    s = `Привязка к панораме: поправка курса ${yaw} (${sure}, ${r.match.toFixed(2)}; сторон ${r.sectors}/12)`;
  }
  if (r.needGlobal) s += '\nARCore сбросил координаты — встаньте на место съёмки и поводите планшетом по сторонам';
  else if (resets.view) s += `\nСбросов ARCore после съёмки: ${resets.view} — свет перепривязан по панораме`;
  return s;
}

function methodName(m) {
  if (!m) return '—';
  if (m.startsWith('floor_fit')) return 'по освещению пола';
  if (m.startsWith('arcore')) return 'по калибровке ARCore';
  if (m.startsWith('irradiance_at_capture_point')) return 'по освещённости от окна';
  return 'нижняя граница';
}

async function pollProcessing(id) {
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    const st = await fetch(`/api/process/status?id=${encodeURIComponent(id)}`, { cache: 'no-store' }).then((r) => r.json());
    if (st.total) $('proc-bar').style.width = `${Math.round((100 * Math.max(0, st.stage - 1)) / st.total)}%`;
    $('proc-stage').textContent = st.stage ? `Шаг ${st.stage} из ${st.total}: ${st.stageName} · ${st.seconds} с` : `${st.seconds ?? 0} с`;
    $('proc-log').textContent = (st.lines || []).slice(-4).join('\n');
    if (st.state === 'done' || st.state === 'error') {
      $('proc-bar').style.width = '100%';
      return st;
    }
  }
}
