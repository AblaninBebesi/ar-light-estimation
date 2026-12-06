// Тесты камеры через getUserMedia: что умеет камера и честно ли меняется яркость кадра
// при смене компенсации экспозиции, выдержки и баланса белого.
import { errStr, round, sleep } from './ui.js';

// sRGB → линейные значения
const LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  LUT[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}
const LO = 12; // темнее — шум
const HI = 243; // светлее — пересвет
const SAMPLE_W = 160;

const KEYS = [
  'width', 'height', 'aspectRatio', 'frameRate', 'facingMode', 'resizeMode', 'deviceId',
  'exposureMode', 'exposureTime', 'exposureCompensation', 'iso',
  'whiteBalanceMode', 'colorTemperature', 'focusMode', 'focusDistance',
  'brightness', 'contrast', 'saturation', 'sharpness', 'torch', 'zoom', 'pointsOfInterest',
];

function pick(obj, keys = KEYS) {
  const o = {};
  for (const k of keys) if (obj && obj[k] !== undefined && k !== 'deviceId') o[k] = obj[k];
  return o;
}

/** Ждёт следующий кадр видео. true — кадр пришёл, false — за 250 мс кадра не было (поток встал). */
function nextFrame(video) {
  return Promise.race([
    new Promise((resolve) => {
      if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(() => resolve(true));
      else setTimeout(() => resolve(true), 40);
    }),
    sleep(250).then(() => false),
  ]);
}

function grab(video, canvas) {
  const w = SAMPLE_W;
  const h = Math.max(1, Math.round((w * video.videoHeight) / video.videoWidth));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(video, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);
  const n = w * h;
  const lin = new Float32Array(n);
  const ok = new Uint8Array(n);
  let sum = 0, clipped = 0, dark = 0, sr = 0, sg = 0, sb = 0;
  for (let i = 0; i < n; i++) {
    const r = data[4 * i], g = data[4 * i + 1], b = data[4 * i + 2];
    const lr = LUT[r], lg = LUT[g], lb = LUT[b];
    const y = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
    lin[i] = y;
    sum += y;
    sr += lr;
    sg += lg;
    sb += lb;
    if (Math.max(r, g, b) > HI) clipped++;
    else if (Math.min(r, g, b) < LO) dark++;
    else ok[i] = 1;
  }
  return { lin, ok, n, mean: sum / n, rgb: [sr / n, sg / n, sb / n], clippedFrac: clipped / n, darkFrac: dark / n };
}

function average(frames) {
  const n = frames[0].n;
  const lin = new Float32Array(n);
  const ok = new Uint8Array(n).fill(1);
  for (const f of frames) {
    for (let i = 0; i < n; i++) {
      lin[i] += f.lin[i] / frames.length;
      ok[i] &= f.ok[i];
    }
  }
  const avg = (key) => frames.reduce((s, f) => s + f[key], 0) / frames.length;
  const rgb = [0, 1, 2].map((c) => frames.reduce((s, f) => s + f.rgb[c], 0) / frames.length);
  return { lin, ok, n, mean: avg('mean'), rgb, clippedFrac: avg('clippedFrac'), darkFrac: avg('darkFrac') };
}

/**
 * Ждём, пока яркость кадра перестанет меняться, затем усредняем 4 кадра.
 * Камера начинает менять экспозицию не сразу, поэтому сначала выжидаем minWait,
 * а стабильным считаем окно из WINDOW кадров с разбросом яркости меньше 1.5 %.
 */
const WINDOW = 12;
async function settle(video, canvas, { minWait = 1200, timeout = 5000 } = {}) {
  const t0 = performance.now();
  await sleep(minWait);
  const means = [];
  let stalled = 0;
  while (performance.now() - t0 < timeout) {
    if (!(await nextFrame(video))) stalled++;
    means.push(grab(video, canvas).mean);
    if (means.length > WINDOW) means.shift();
    if (means.length === WINDOW) {
      const lo = Math.min(...means);
      const hi = Math.max(...means);
      if (hi - lo <= 0.015 * Math.max(hi, 1e-4)) break;
    }
  }
  const frames = [];
  for (let k = 0; k < 4; k++) {
    if (!(await nextFrame(video))) stalled++;
    frames.push(grab(video, canvas));
  }
  return { ...average(frames), settleMs: Math.round(performance.now() - t0), stalledFrames: stalled };
}

/** Медиана отношения яркостей b/a по пикселям, которые не пересвечены и не тёмные в обоих кадрах. */
function ratio(a, b) {
  const rs = [];
  for (let i = 0; i < a.n; i++) {
    if (a.ok[i] && b.ok[i] && a.lin[i] > 1e-3) rs.push(b.lin[i] / a.lin[i]);
  }
  if (rs.length < 100) return { ratio: null, pixels: rs.length };
  rs.sort((x, y) => x - y);
  return { ratio: rs[rs.length >> 1], pixels: rs.length };
}

async function tryApply(track, c) {
  try {
    await track.applyConstraints({ advanced: [c] });
    return { ok: true };
  } catch (e) {
    return { ok: false, error: errStr(e) };
  }
}

const brief = (m) => ({
  meanLinear: round(m.mean, 4),
  clippedFrac: round(m.clippedFrac, 3),
  darkFrac: round(m.darkFrac, 3),
  settleMs: m.settleMs,
  stalledFrames: m.stalledFrames,
});

/**
 * Оценка ряда «ожидали / намерили».
 * Кривая отклика камеры — не sRGB, поэтому точного совпадения с ожиданием не ждём.
 * Проверяем, что яркость меняется монотонно, и считаем наклон k в лог-лог координатах:
 * намерили ≈ ожидали^k. k = 1 — камера ведёт себя как sRGB; другое k — нужна калибровка отклика.
 */
function judge(rows) {
  const valid = rows.filter((r) => r.measured != null && r.expected !== 1);
  if (!valid.length) return { verdict: 'нет данных', state: null };
  if (valid.every((r) => Math.abs(Math.log2(r.measured)) < 0.15)) {
    return { verdict: 'яркость не меняется — параметр не действует', state: false };
  }
  const sorted = [...valid].sort((a, b) => a.expected - b.expected);
  const monotonic = sorted.every((r, i) => i === 0 || r.measured > sorted[i - 1].measured);
  let num = 0;
  let den = 0;
  for (const r of valid) {
    const le = Math.log(r.expected);
    num += le * Math.log(r.measured);
    den += le * le;
  }
  const slope = round(num / den, 2);
  const stalled = rows.some((r) => r.stalledFrames > 4);
  if (stalled) return { verdict: 'видеопоток подвисал — результат ненадёжен', state: null, monotonic, slope };
  if (!monotonic) return { verdict: 'яркость меняется немонотонно', state: null, monotonic, slope };
  return {
    verdict: `действует, яркость растёт монотонно; наклон ${slope} (1 — как sRGB)`,
    state: true,
    monotonic,
    slope,
  };
}

async function evTest(ctx, lockMode) {
  const { track, video, canvas, caps, log } = ctx;
  const ec = caps.exposureCompensation;
  const step = ec.step > 0 ? ec.step : 1;
  const snap = (ev) => Math.min(ec.max, Math.max(ec.min, ec.min + Math.round((ev - ec.min) / step) * step));
  const ev0 = snap(0);

  log(`EV-тест (${lockMode}): сброс в continuous, EV ${round(ev0, 2)}`);
  await tryApply(track, { exposureMode: 'continuous', exposureCompensation: ev0 });
  let ref = await settle(video, canvas);
  let lock = null;
  if (lockMode !== 'continuous') {
    lock = await tryApply(track, { exposureMode: lockMode });
    ref = await settle(video, canvas);
  }
  const afterLock = pick(track.getSettings());

  const rows = [];
  for (const ev of [-2, -1, 1, 2, 0]) {
    const target = snap(ev);
    if (ev !== 0 && target === ev0) continue; // вне диапазона
    const ap = await tryApply(track, { exposureCompensation: target });
    const m = await settle(video, canvas);
    const r = ratio(ref, m);
    const s = track.getSettings();
    rows.push({
      ev: round(target, 3),
      applied: ap.ok ? true : ap.error,
      settingsEv: s.exposureCompensation,
      settingsMode: s.exposureMode,
      expected: round(2 ** (target - ev0), 3),
      measured: r.ratio == null ? null : round(r.ratio, 3),
      pixels: r.pixels,
      ...brief(m),
    });
    log(`  EV ${round(target, 2)}: ожидали ×${round(2 ** (target - ev0), 2)}, намерили ${r.ratio == null ? '—' : '×' + round(r.ratio, 2)} (${r.pixels} пикс.)`);
  }
  const back = rows.find((r) => r.expected === 1);
  return {
    lockMode,
    lockApplied: lock,
    settingsAfterLock: afterLock,
    reference: brief(ref),
    rows,
    ...judge(rows),
    returnToZero: back?.measured ?? null,
  };
}

async function exposureTimeTest(ctx) {
  const { track, video, canvas, caps, log } = ctx;
  if (!caps.exposureMode?.includes('manual') || !caps.exposureTime) {
    return { skipped: 'камера не сообщает exposureMode "manual" или exposureTime' };
  }
  await tryApply(track, { exposureMode: 'continuous' });
  await settle(video, canvas);
  const sAuto = track.getSettings();
  const et = caps.exposureTime;
  const fps = sAuto.frameRate || 30;
  // exposureTime — в единицах по 100 мкс. Выдержка, равная длительности кадра, иногда даёт
  // «setPhotoOptions failed» и подвешивает поток, поэтому берём с запасом 10 %.
  const hi = Math.min(et.max, (0.9 * 10000) / fps);
  const clampT = (t) => Math.min(hi, Math.max(et.min, t));
  const t0 = sAuto.exposureTime > 0 ? sAuto.exposureTime : 100;
  const times = [...new Set([t0 / 4, t0 / 2, t0, t0 * 2].map(clampT).map((t) => round(t, 2)))];

  const base = { exposureMode: 'manual' };
  if (caps.iso) base.iso = Math.min(caps.iso.max, Math.max(caps.iso.min, sAuto.iso || 200));

  const rows = [];
  let ref = null;
  for (const t of times) {
    const ap = await tryApply(track, { ...base, exposureTime: t });
    const m = await settle(video, canvas);
    const s = track.getSettings();
    if (!ref) ref = { m, t };
    const r = ratio(ref.m, m);
    rows.push({
      exposureTime: t,
      exposureMs: round(t / 10, 2),
      applied: ap.ok ? true : ap.error,
      settingsExposureTime: s.exposureTime,
      settingsIso: s.iso,
      settingsMode: s.exposureMode,
      expected: round(t / ref.t, 3),
      measured: r.ratio == null ? null : round(r.ratio, 3),
      pixels: r.pixels,
      ...brief(m),
    });
    log(`  выдержка ${round(t / 10, 2)} мс: ожидали ×${round(t / ref.t, 2)}, намерили ${r.ratio == null ? '—' : '×' + round(r.ratio, 2)}`);
  }
  return { autoSettings: pick(sAuto), base, rows, ...judge(rows) };
}

async function whiteBalanceTest(ctx) {
  const { track, video, canvas, caps, log } = ctx;
  if (!caps.whiteBalanceMode?.includes('manual') || !caps.colorTemperature) {
    return { skipped: 'камера не сообщает whiteBalanceMode "manual" или colorTemperature' };
  }
  const ct = caps.colorTemperature;
  const temps = [3000, 6500].map((t) => Math.min(ct.max, Math.max(ct.min, t)));
  const rows = [];
  for (const T of temps) {
    const ap = await tryApply(track, { whiteBalanceMode: 'manual', colorTemperature: T });
    const m = await settle(video, canvas);
    const s = track.getSettings();
    rows.push({
      colorTemperature: T,
      applied: ap.ok ? true : ap.error,
      settingsMode: s.whiteBalanceMode,
      settingsTemperature: s.colorTemperature,
      rgbLinear: m.rgb.map((x) => round(x, 4)),
      redToBlue: round(m.rgb[0] / Math.max(m.rgb[2], 1e-6), 3),
    });
    log(`  баланс белого ${T} K: R/B = ${round(m.rgb[0] / Math.max(m.rgb[2], 1e-6), 2)}`);
  }
  const [a, b] = rows;
  const change = a && b ? Math.abs(Math.log(b.redToBlue / a.redToBlue)) : 0;
  const works = change > 0.1;
  await tryApply(track, { whiteBalanceMode: 'continuous' });
  return {
    rows,
    verdict: works ? 'цвет кадра меняется — ручной баланс действует' : 'цвет кадра почти не меняется',
    state: works,
  };
}

export async function runCameraTests({ video, log }) {
  const out = { startedAt: new Date().toISOString() };
  if (!navigator.mediaDevices?.getUserMedia) {
    out.error = 'getUserMedia недоступен';
    return out;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
  } catch (e) {
    out.error = errStr(e);
    return out;
  }
  const track = stream.getVideoTracks()[0];
  try {
    video.srcObject = stream;
    video.classList.add('active');
    await video.play();
    await sleep(1000);

    out.label = track.label;
    out.supportedConstraints = pick(navigator.mediaDevices.getSupportedConstraints());
    let caps = track.getCapabilities ? track.getCapabilities() : {};
    if (!caps.exposureMode && !caps.whiteBalanceMode) {
      // Chrome иногда заполняет эти поля с задержкой
      await sleep(1500);
      caps = track.getCapabilities();
    }
    out.capabilities = pick(caps);
    out.initialSettings = pick(track.getSettings());
    log(`Камера: ${track.label}`);
    log(`Режимы экспозиции: ${caps.exposureMode?.join(', ') ?? 'не сообщаются'}`);

    if ('ImageCapture' in window) {
      try {
        const pc = await new ImageCapture(track).getPhotoCapabilities();
        out.photoCapabilities = { imageWidth: pc.imageWidth, imageHeight: pc.imageHeight, fillLightMode: pc.fillLightMode };
      } catch (e) {
        out.photoCapabilities = { error: errStr(e) };
      }
    }

    const ctx = { track, video, canvas: document.createElement('canvas'), caps, log };

    // «Замочек» (single-shot) Chrome здесь не предлагает, а manual без выдержки ведёт себя
    // как обычный автомат, поэтому компенсацию проверяем только в режиме continuous.
    if (caps.exposureCompensation) {
      out.evTests = [await evTest(ctx, 'continuous')];
    } else {
      out.evTests = { skipped: 'камера не сообщает exposureCompensation' };
    }

    // Баланс белого — до ручной выдержки: неудачная выдержка может подвесить поток.
    log('Тест баланса белого…');
    out.whiteBalanceTest = await whiteBalanceTest(ctx);
    log('Тест ручной выдержки…');
    out.exposureTimeTest = await exposureTimeTest(ctx);
    log('Готово.');
  } catch (e) {
    out.error = errStr(e);
    log(`Ошибка: ${out.error}`);
  } finally {
    track.stop();
    video.srcObject = null;
    video.classList.remove('active');
  }
  return out;
}
