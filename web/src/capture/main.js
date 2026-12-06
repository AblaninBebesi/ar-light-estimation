// Этап 1: съёмка окружения. Кадры камеры WebXR с позами ARCore уходят на dev-сервер
// в data/sessions/<id>/ (frames/*.jpg + session.json). Формат описан в PLAN.md.
import { ARCORE_UNITS_PER_METER } from '../device.js';
import { intrinsicsFromProjection } from '../geometry.js';
import { createCameraReader, rowsToImageData } from '../xr/camera-reader.js';
import { Coverage } from './coverage.js';
import { Uploader } from './uploader.js';

const CFG = {
  frameLongSide: 864, // кадр уменьшаем до 864 px по длинной стороне (камера даёт 1728×1080)
  minIntervalMs: 300, // не чаще ~3 кадров в секунду
  minRotationDeg: 4, // новый кадр — после поворота хотя бы на 4°…
  maxIdleMs: 2000, // …или раз в 2 с, если планшет почти неподвижен
  maxAngularSpeedDeg: 25, // при более быстром повороте кадр смазан — не берём
  maxFrames: 400,
  maxPendingUploads: 8, // если сеть не успевает — пропускаем кадры, а не копим память
  jpegQuality: 0.92,
  driftWarnMeters: 0.15, // смещение камеры от точки старта, после которого предупреждаем
};

const $ = (id) => document.getElementById(id);
const r = (x, d = 3) => Math.round(x * 10 ** d) / 10 ** d;
const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : null;
};

function stamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}_${p(d.getHours())}-${p(d.getMinutes())}`;
}

function sanitize(s) {
  return s.trim().replace(/\s+/g, '-').replace(/[^\p{L}\p{N}_-]/gu, '').slice(0, 40);
}

/** Угол между двумя ориентациями (кватернионы), в градусах. */
function quatAngleDeg(a, b) {
  const dot = Math.abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
  return (2 * Math.acos(Math.min(1, dot)) * 180) / Math.PI;
}

function showResult(lines, cls = '') {
  const el = $('result');
  el.replaceChildren();
  for (const line of [].concat(lines)) {
    const div = document.createElement('div');
    div.className = cls;
    div.textContent = line;
    el.append(div);
  }
}

function encodeJpeg(imageData, quality) {
  const canvas = new OffscreenCanvas(imageData.width, imageData.height);
  canvas.getContext('2d').putImageData(imageData, 0, 0);
  return canvas.convertToBlob({ type: 'image/jpeg', quality });
}

function collectPlanes(frame, refSpace) {
  const out = [];
  if (!frame.detectedPlanes) return out;
  for (const plane of frame.detectedPlanes) {
    const p = frame.getPose(plane.planeSpace, refSpace);
    if (!p) continue;
    out.push({
      orientation: plane.orientation,
      pose: Array.from(p.transform.matrix, (x) => r(x, 5)),
      polygon: plane.polygon.map((q) => [r(q.x), r(q.y), r(q.z)]),
    });
  }
  return out;
}

$('btn-start').addEventListener('click', async () => {
  const room = sanitize($('room').value) || 'komnata';
  const id = `${stamp()}_${room}`;
  let session;
  try {
    // requestSession должен быть первым await — нужна активация пользователем
    session = await navigator.xr.requestSession('immersive-ar', {
      requiredFeatures: ['camera-access'],
      optionalFeatures: ['local-floor', 'hit-test', 'plane-detection', 'light-estimation', 'dom-overlay'],
      domOverlay: { root: $('overlay') },
    });
  } catch (e) {
    showResult(`Не удалось запустить AR: ${e.name}: ${e.message}`, 'bad');
    return;
  }
  $('btn-start').disabled = true;
  try {
    await runCapture(session, id, room);
  } catch (e) {
    showResult(`Ошибка съёмки: ${e.name}: ${e.message}`, 'bad');
    session.end().catch(() => {});
  }
  $('btn-start').disabled = false;
});

async function runCapture(session, id, room) {
  const overlay = $('overlay');
  const uploader = new Uploader();
  const meta = {
    id,
    room,
    startedAt: new Date().toISOString(),
    userAgent: navigator.userAgent,
    arcoreUnitsPerMeter: ARCORE_UNITS_PER_METER,
    config: CFG,
  };
  showResult('Подключаюсь к серверу…');
  await uploader.start(id, meta);

  overlay.classList.add('active');
  overlay.addEventListener('beforexrselect', (e) => e.preventDefault());

  const gl = document.createElement('canvas').getContext('webgl2', { xrCompatible: true, alpha: true, antialias: false });
  const layer = new XRWebGLLayer(session, gl);
  session.updateRenderState({ baseLayer: layer });
  const glBinding = new XRWebGLBinding(session, gl);
  const reader = createCameraReader(gl);

  let refSpace;
  let refSpaceName = 'local-floor';
  try {
    refSpace = await session.requestReferenceSpace('local-floor');
  } catch {
    refSpace = await session.requestReferenceSpace('local');
    refSpaceName = 'local';
  }
  const viewerSpace = await session.requestReferenceSpace('viewer');
  let hitSource = null;
  try {
    hitSource = await session.requestHitTestSource({ space: viewerSpace });
  } catch {
    // без hit-test пол не найдём, но снимать можно
  }
  let lightProbe = null;
  try {
    lightProbe = await session.requestLightProbe();
  } catch {
    // оценка света ARCore — только для справки
  }
  const enabledFeatures = session.enabledFeatures ? Array.from(session.enabledFeatures) : null;

  const coverage = new Coverage(120, 60);
  const covCtx = $('cov').getContext('2d');
  const frames = [];
  const floorSamples = [];
  let planes = [];
  const st = { xrFrames: 0, noPose: 0, emulated: 0, skippedFast: 0, skippedBacklog: 0, encodeErrors: 0 };
  let capturing = true;
  let finishing = false;
  let endRequested = false;
  let prevQ = null;
  let prevT = null;
  let speed = 0;
  let lastCap = null;
  let startPos = null;
  let drift = 0;
  let maxDrift = 0;
  let lastHitT = -1e9;
  let lastPlanesT = -1e9;
  let lastUiT = -1e9;
  let latestLight = null;
  let tracking = 'нет';
  const t0 = performance.now();

  $('btn-pause').onclick = () => {
    capturing = !capturing;
    $('btn-pause').textContent = capturing ? 'Пауза' : 'Продолжить';
  };
  $('btn-finish').disabled = false;
  $('btn-finish').textContent = 'Завершить';
  $('btn-pause').textContent = 'Пауза';
  $('btn-finish').onclick = () => {
    finishing = true;
    $('btn-finish').disabled = true;
    $('btn-finish').textContent = 'Завершаю…';
  };

  const ended = new Promise((resolve) => session.addEventListener('end', resolve, { once: true }));

  const updateUi = (t) => {
    if (t - lastUiT < 200) return;
    lastUiT = t;
    coverage.draw(covCtx);
    const cs = coverage.stats();
    const fy = floorSamples.length ? median(floorSamples.map((p) => p[1])) : null;
    const driftCm = (100 * drift) / ARCORE_UNITS_PER_METER;
    const lines = [
      [`Кадров: ${frames.length} · отправлено ${uploader.sent}${uploader.pending ? `, в очереди ${uploader.pending}` : ''}${uploader.failed ? `, ошибок ${uploader.failed}` : ''}`, uploader.failed ? 'bad' : ''],
      [`Покрытие: ${cs.all}% · потолок ${cs.ceiling}% · стены ${cs.middle}% · пол ${cs.floor}%`, cs.ceiling < 50 ? 'warn' : 'ok'],
      [`Поворот: ${speed.toFixed(0)}°/с`, speed > CFG.maxAngularSpeedDeg ? 'bad' : 'ok'],
      [`Смещение от точки старта: ${driftCm.toFixed(0)} см`, drift / ARCORE_UNITS_PER_METER > CFG.driftWarnMeters ? 'bad' : 'ok'],
      [fy == null ? 'Пол: не найден — наведите кружок на пол' : `Пол: найден, y = ${fy.toFixed(2)} (${floorSamples.length} точек)`, fy == null ? 'warn' : 'ok'],
      [`Отслеживание: ${tracking}${capturing ? '' : ' · ПАУЗА'}`, tracking === 'есть' ? 'ok' : 'bad'],
    ];
    $('status').replaceChildren(
      ...lines.map(([text, cls]) => {
        const div = document.createElement('div');
        div.textContent = text;
        div.className = cls;
        return div;
      }),
    );
    let warning = '';
    if (tracking !== 'есть') warning = 'Отслеживание потеряно — поводите планшетом медленно';
    else if (speed > CFG.maxAngularSpeedDeg) warning = 'Медленнее!';
    else if (drift / ARCORE_UNITS_PER_METER > CFG.driftWarnMeters) warning = 'Вращайтесь на месте — вернитесь к точке старта';
    else if (frames.length >= CFG.maxFrames) warning = 'Достаточно кадров — нажмите «Завершить»';
    $('warning').textContent = warning;
  };

  const onFrame = (t, frame) => {
    if (endRequested) return;
    session.requestAnimationFrame(onFrame);
    st.xrFrames++;
    gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (t - lastPlanesT > 2000 || finishing) {
      lastPlanesT = t;
      planes = collectPlanes(frame, refSpace);
    }
    if (finishing) {
      endRequested = true;
      session.end().catch(() => {});
      return;
    }

    const pose = frame.getViewerPose(refSpace);
    if (!pose) {
      st.noPose++;
      tracking = 'потеряно';
      prevQ = null;
      updateUi(t);
      return;
    }
    tracking = pose.emulatedPosition ? 'восстанавливается' : 'есть';
    const view = pose.views[0];
    const M = view.transform.matrix;
    const q = view.transform.orientation;
    const pos = view.transform.position;

    // угловая скорость (сглаженная)
    if (prevQ && t > prevT) {
      const inst = quatAngleDeg(prevQ, q) / ((t - prevT) / 1000);
      speed = 0.7 * speed + 0.3 * inst;
    }
    prevQ = { x: q.x, y: q.y, z: q.z, w: q.w };
    prevT = t;

    // оценка света ARCore — сохраняем вместе с кадрами для справки
    if (lightProbe) {
      const est = frame.getLightEstimate(lightProbe);
      if (est) {
        const d = est.primaryLightDirection;
        const i = est.primaryLightIntensity;
        const sh = est.sphericalHarmonicsCoefficients;
        latestLight = {
          direction: [r(d.x), r(d.y), r(d.z)],
          intensity: [r(i.x), r(i.y), r(i.z)],
          sh0: [r(sh[0], 4), r(sh[1], 4), r(sh[2], 4)],
        };
      }
    }

    // пол: попадания hit-test на горизонтальную поверхность ниже камеры
    if (hitSource && t - lastHitT > 250) {
      lastHitT = t;
      const hits = frame.getHitTestResults(hitSource);
      const hp = hits.length ? hits[0].getPose(refSpace) : null;
      $('reticle').classList.toggle('hit', !!hp);
      if (hp) {
        const m = hp.transform.matrix; // ось Y позы попадания — нормаль поверхности
        const p = hp.transform.position;
        if (m[5] > 0.9 && p.y < pos.y - 0.3 && floorSamples.length < 1000) floorSamples.push([r(p.x), r(p.y), r(p.z)]);
      }
    }

    const cam = view.camera;
    const K = cam ? intrinsicsFromProjection(view.projectionMatrix, cam.width, cam.height) : null;
    coverage.setCurrentView(M, K);

    if (startPos) {
      drift = Math.hypot(pos.x - startPos[0], pos.y - startPos[1], pos.z - startPos[2]);
      maxDrift = Math.max(maxDrift, drift);
    }

    // решение о съёмке кадра
    if (capturing && cam && frames.length < CFG.maxFrames) {
      const sinceT = lastCap ? t - lastCap.t : Infinity;
      const rot = lastCap ? quatAngleDeg(lastCap.q, q) : Infinity;
      if (sinceT >= CFG.minIntervalMs && (rot >= CFG.minRotationDeg || sinceT >= CFG.maxIdleMs)) {
        if (pose.emulatedPosition) st.emulated++;
        else if (speed > CFG.maxAngularSpeedDeg) st.skippedFast++;
        else if (uploader.pending > CFG.maxPendingUploads) st.skippedBacklog++;
        else {
          const scale = CFG.frameLongSide / Math.max(cam.width, cam.height);
          const fw = Math.round(cam.width * scale);
          const fh = Math.round(cam.height * scale);
          const img = reader.read(glBinding.getCameraImage(cam), fw, fh);
          gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
          const imageData = rowsToImageData(img);
          const n = frames.length + 1;
          frames.push({
            n,
            file: `frames/${String(n).padStart(6, '0')}.jpg`,
            t: r(t - t0, 1),
            w: fw,
            h: fh,
            cameraWidth: cam.width,
            cameraHeight: cam.height,
            pose: Array.from(M),
            proj: Array.from(view.projectionMatrix),
            angularSpeed: r(speed, 1),
            light: latestLight,
          });
          lastCap = { t, q: { x: q.x, y: q.y, z: q.z, w: q.w } };
          if (!startPos) startPos = [pos.x, pos.y, pos.z];
          coverage.addFrame(M, K);
          encodeJpeg(imageData, CFG.jpegQuality)
            .then((blob) => uploader.enqueue(n, blob))
            .catch(() => st.encodeErrors++);
        }
      }
    }
    updateUi(t);
  };
  session.requestAnimationFrame(onFrame);
  showResult('Идёт съёмка…');

  await ended;
  overlay.classList.remove('active');

  const floorY = floorSamples.length ? median(floorSamples.map((p) => p[1])) : null;
  const cs = coverage.stats();
  const sessionJson = {
    version: 1,
    ...meta,
    finishedAt: new Date().toISOString(),
    referenceSpace: refSpaceName,
    enabledFeatures,
    conventions:
      'pose/proj — column-major 4×4 из WebXR; камера смотрит вдоль −z, y вверх; кадр уже перевёрнут в нормальную ориентацию (строка 0 — верх)',
    frames,
    floorSamples,
    floorY,
    planes,
    stats: {
      ...st,
      captured: frames.length,
      durationSec: r((performance.now() - t0) / 1000, 1),
      coverage: cs,
      maxDriftMeters: r(maxDrift / ARCORE_UNITS_PER_METER),
    },
    coverageGrid: { w: coverage.w, h: coverage.h, counts: Array.from(coverage.counts) },
  };

  showResult(`Сохраняю: ${frames.length} кадров, жду отправки…`);
  const res = await uploader.finish(sessionJson);
  showResult(
    [
      `Сохранено: ${res.dir} — ${res.frames} кадров из ${frames.length}${uploader.failed ? `, не отправлено ${uploader.failed}` : ''}.`,
      `Покрытие ${cs.all}% (потолок ${cs.ceiling}%, стены ${cs.middle}%, пол ${cs.floor}%), смещение до ${Math.round(100 * sessionJson.stats.maxDriftMeters)} см.`,
      `Пол: ${floorY == null ? 'не найден' : `y = ${floorY.toFixed(2)}`}. Плоскостей: ${planes.length}.`,
      `Панорама на ПК (в папке cv): python -m pipeline.panorama ../data/sessions/${id}`,
    ],
    uploader.failed ? 'warn' : 'ok',
  );
}
