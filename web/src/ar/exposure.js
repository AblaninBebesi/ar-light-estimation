// Сверка живого кадра камеры с HDR-панорамой — две задачи за один проход по пикселям.
//
// 1. Привязка по курсу. Свет посчитан в системе панорамы, а она собрана по уточнённым поворотам (этап 1),
//    которые к концу съёмки расходятся с текущим курсом ARCore на несколько градусов (дрейф); если же ARCore
//    потерял отслеживание и перезапустил систему координат, расхождение может быть любым. Ищем поворот ψ
//    вокруг вертикали, при котором кадр лучше всего совпадает с панорамой: корреляция log-яркости
//    (не зависит от экспозиции камеры) для всех 256 сдвигов по долготе (шаг 1,4°). Из обеих сторон вычитаем
//    среднюю log-яркость панорамы на той же широте: иначе корреляцию забивает перепад «светлый потолок —
//    тёмный пол», который совпадает при любом курсе.
//    Одиночный кадр бывает неоднозначен (два похожих окна с занавесками — «двойники» через 106°), поэтому:
//    малую поправку (±25°, дрейф) ищем всегда — двойников так близко нет; большую (сброс ARCore) принимаем,
//    только когда кадры набраны минимум с трёх сторон (кривые усредняются по секторам направления взгляда).
//    Панорама — вид из точки съёмки, поэтому курс уточняем, только пока камера рядом с ней (±0,4 м по полу,
//    ±0,35 м по высоте): с болванками в 1–2 м от места съёмки и у пола параллакс стен — десятки градусов,
//    и сверка «уводила» поправку (испытание 2026-11-28_18-09). Вдали поправка замирает, экспозиция считается.
// 2. Экспозиция. Камера продолжает менять экспозицию, а свет — в единицах панорамы (этап 2): медиана
//    log₂(кадр / панорама) при найденном ψ — текущее усиление камеры g. Рендер: пиксель = sRGB(обрезка(g · L)),
//    как у камеры (LinearToneMapping).
import { intrinsicsFromProjection } from '../geometry.js';

const LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  LUT[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}
const LO = 8;
const HI = 240;
const SECTORS = 12; // секторы курса взгляда по 30°
const LOCAL_DEG = 25; // окно поиска малой поправки вокруг текущей привязки
const MIN_MATCH = 0.3; // ниже — кадр почти не похож на панораму (люди, пустая стена), поправку не меняем
// Большой поворот принимаем строже: в 2026-11-29_19-51_komnata_lib первый захват при совпадении 0,31 дал −11,8°,
// а настоящий поворот (−0,5°, стабильно 50 с) нашёлся при 0,44–0,54.
const LOCK_MATCH = 0.4;
const NEAR_H_M = 0.4; // насколько можно отойти от точки съёмки по полу, чтобы ещё уточнять курс
const NEAR_V_M = 0.35; // и по высоте

export class PanoramaMatcher {
  /**
   * radiance — Float32Array (w·h·3), наше equirect: строка 0 — верх, долгота от −z (см. cv/pipeline/geometry.py).
   * opts.initialYawDeg — ожидаемая поправка курса (дрейф ARCore к концу съёмки, считается на ПК);
   * opts.center — точка съёмки [x, y, z] в мире ARCore, opts.k — единиц ARCore на метр.
   */
  constructor(radiance, w, h, { initialYawDeg = 0, center = null, k = 1, awaitCenter = false } = {}) {
    this.center = center;
    this.k = k;
    // библиотека: где точка съёмки в этой AR-сессии, неизвестно, пока снимающий не встанет на неё и не скажет
    this.awaitCenter = awaitCenter;
    this.w = w;
    this.h = h;
    this.Y = new Float32Array(w * h);
    this.LP = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const y = 0.2126 * radiance[3 * i] + 0.7152 * radiance[3 * i + 1] + 0.0722 * radiance[3 * i + 2];
      this.Y[i] = y;
      this.LP[i] = Math.log2(Math.max(y, 1e-6));
    }
    // то же без средней по широте — для сверки по курсу
    this.rowMean = new Float32Array(h);
    this.LPh = new Float32Array(w * h);
    for (let r = 0; r < h; r++) {
      let sum = 0;
      for (let c = 0; c < w; c++) sum += this.LP[r * w + c];
      this.rowMean[r] = sum / w;
      for (let c = 0; c < w; c++) this.LPh[r * w + c] = this.LP[r * w + c] - this.rowMean[r];
    }
    this.colDeg = 360 / w;
    this.log2Gain = null;
    this.yawDeg = initialYawDeg; // применённая поправка курса ψ: долгота в панораме = долгота в мире ARCore + ψ
    this.anchor = Math.round(initialYawDeg / this.colDeg); // центр окна малой поправки, в столбцах панорамы
    this.resets = 0;
    this.clear();
  }

  clear() {
    this.sectors = Array.from({ length: SECTORS }, () => ({ curve: new Float32Array(this.w), n: 0 }));
    this.needGlobal = false;
  }

  /** Точка съёмки в текущей системе ARCore (после перепривязки к месту, где стоит снимающий). */
  setCenter(center) {
    this.center = center;
    this.awaitCenter = false;
  }

  /** ARCore сообщил о сбросе системы координат: старые кривые больше не годятся, нужна полная перепривязка. */
  reset() {
    this.resets++;
    this.clear();
    this.needGlobal = true;
  }

  /**
   * img — { pixels (RGBA, строки снизу вверх, как после readPixels), w, h }; view — XRView текущего кадра.
   * Возвращает { log2Gain, yawDeg, match, frameMatch, jumped, sectors, needGlobal, near, offsetM, heightOffsetM }
   * или null, если сравнивать не с чем; вдали от точки съёмки match = null (курс не уточнялся).
   */
  update(img, view) {
    const { pixels, w, h } = img;
    const K = intrinsicsFromProjection(view.projectionMatrix, w, h);
    const M = view.transform.matrix;
    const W = this.w;
    const n0 = w * h;
    const rowOff = new Int32Array(n0);
    const col = new Int32Array(n0);
    const logF = new Float32Array(n0);
    let n = 0;
    for (let row = 0; row < h; row++) {
      const y = h - 1 - row; // readPixels: строки снизу вверх
      for (let x = 0; x < w; x++) {
        const i = 4 * (row * w + x);
        const r = pixels[i], g = pixels[i + 1], b = pixels[i + 2];
        if (Math.max(r, g, b) >= HI || Math.min(r, g, b) <= LO) continue;
        // луч камеры → направление в мире ARCore
        const cx = (x + 0.5 - K.cx) / K.fx;
        const cy = -(y + 0.5 - K.cy) / K.fy;
        const dx = M[0] * cx + M[4] * cy - M[8];
        const dy = M[1] * cx + M[5] * cy - M[9];
        const dz = M[2] * cx + M[6] * cy - M[10];
        const len = Math.hypot(dx, dy, dz);
        const lon = Math.atan2(dx / len, -dz / len);
        const lat = Math.asin(Math.max(-1, Math.min(1, dy / len)));
        rowOff[n] = Math.min(this.h - 1, Math.floor(((Math.PI / 2 - lat) / Math.PI) * this.h)) * W;
        col[n] = Math.min(W - 1, Math.floor(((lon + Math.PI) / (2 * Math.PI)) * W));
        logF[n] = Math.log2(0.2126 * LUT[r] + 0.7152 * LUT[g] + 0.0722 * LUT[b]);
        n++;
      }
    }
    if (n < 50) return null;

    // --- курс: только рядом с точкой съёмки (иначе параллакс) ---
    let offH = 0, offV = 0;
    if (this.center) {
      offH = Math.hypot(M[12] - this.center[0], M[14] - this.center[2]) / this.k;
      offV = Math.abs(M[13] - this.center[1]) / this.k;
    }
    const near = !this.awaitCenter && offH <= NEAR_H_M && offV <= NEAR_V_M;
    const reg = near ? this.register(n, col, rowOff, logF, M) : { match: null, frameMatch: null, jumped: false };
    const wrap = (s) => ((s % W) + W) % W;

    // --- экспозиция при найденном повороте ---
    const shift = wrap(Math.round(this.yawDeg / this.colDeg));
    const ratios = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let c = col[i] + shift;
      if (c >= W) c -= W;
      ratios[i] = logF[i] - this.LP[rowOff[i] + c];
    }
    ratios.sort();
    const med = ratios[n >> 1];
    this.log2Gain = this.log2Gain == null ? med : 0.7 * this.log2Gain + 0.3 * med;

    const filled = this.sectors.filter((sc) => sc.n).length;
    return { log2Gain: this.log2Gain, yawDeg: this.yawDeg, ...reg, sectors: filled, needGlobal: this.needGlobal,
      near, offsetM: Math.round(offH * 100) / 100, heightOffsetM: Math.round(offV * 100) / 100 };
  }

  /** Кривая совпадения по курсу для кадра → секторы → поправка this.yawDeg. */
  register(n, col, rowOff, logF, M) {
    const W = this.w;
    // --- корреляция для всех сдвигов по долготе (каждый 2-й пиксель: кадр мельче панорамы по углу втрое) ---
    const m = (n + 1) >> 1;
    const a = new Float32Array(m);
    let ma = 0;
    for (let i = 0, j = 0; i < n; i += 2, j++) {
      a[j] = logF[i] - this.rowMean[rowOff[i] / W];
      ma += a[j];
    }
    ma /= m;
    let saa = 0;
    for (let j = 0; j < m; j++) {
      a[j] -= ma;
      saa += a[j] * a[j];
    }
    const ncc = new Float32Array(W);
    for (let s = 0; s < W; s++) {
      let sb = 0, sbb = 0, sab = 0;
      for (let i = 0, j = 0; i < n; i += 2, j++) {
        let c = col[i] + s;
        if (c >= W) c -= W;
        const bv = this.LPh[rowOff[i] + c];
        sb += bv;
        sbb += bv * bv;
        sab += a[j] * bv;
      }
      const vb = sbb - (sb * sb) / m;
      ncc[s] = saa > 0 && vb > 0 ? sab / Math.sqrt(saa * vb) : 0;
    }
    // в сектор направления взгляда (курс оси камеры в мире ARCore)
    const fwdYaw = Math.atan2(-M[8], M[10]);
    const sec = this.sectors[Math.min(SECTORS - 1, Math.floor(((fwdYaw + Math.PI) / (2 * Math.PI)) * SECTORS))];
    if (sec.n === 0) sec.curve.set(ncc);
    else for (let s = 0; s < W; s++) sec.curve[s] = 0.5 * sec.curve[s] + 0.5 * ncc[s];
    sec.n++;

    // средняя кривая по заполненным секторам — каждая сторона комнаты с равным весом
    const filled = [];
    this.sectors.forEach((sc, i) => sc.n && filled.push(i));
    const curve = new Float32Array(W);
    for (const i of filled) for (let s = 0; s < W; s++) curve[s] += this.sectors[i].curve[s] / filled.length;
    let maxGap = SECTORS;
    if (filled.length > 1) {
      maxGap = 0;
      for (let j = 0; j < filled.length; j++) maxGap = Math.max(maxGap, (filled[(j + 1) % filled.length] - filled[j] + SECTORS) % SECTORS || SECTORS);
    }
    const arcDeg = (SECTORS - maxGap + 1) * (360 / SECTORS); // сколько градусов охватывают взгляды
    const wrap = (s) => ((s % W) + W) % W;
    const dist = (a, b) => Math.min(wrap(a - b), wrap(b - a));

    // большая поправка (сброс ARCore) — только если смотрели в разные стороны и пик однозначен
    let jumped = false;
    if (filled.length >= 3 && arcDeg >= 90) {
      let g = 0;
      for (let s = 1; s < W; s++) if (curve[s] > curve[g]) g = s;
      let second = -1;
      for (let s = 0; s < W; s++) if (dist(s, g) * this.colDeg > 20) second = Math.max(second, curve[s]);
      const farFromAnchor = dist(g, this.anchor) * this.colDeg > LOCAL_DEG;
      if (curve[g] > LOCK_MATCH && curve[g] - second > 0.08 && (farFromAnchor || this.needGlobal)) {
        jumped = farFromAnchor;
        this.anchor = g;
        this.needGlobal = false;
      }
    }

    // малая поправка: максимум в окне ±25° вокруг привязки, с уточнением параболой
    const half = Math.round(LOCAL_DEG / this.colDeg);
    let best = this.anchor;
    for (let d = -half; d <= half; d++) if (curve[wrap(this.anchor + d)] > curve[wrap(best)]) best = this.anchor + d;
    const c0 = curve[wrap(best)], cm = curve[wrap(best - 1)], cp = curve[wrap(best + 1)];
    const den = cm - 2 * c0 + cp;
    const sub = den < 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (cm - cp)) / den)) : 0;
    let est = (best + sub) * this.colDeg;
    est = ((est + 540) % 360) - 180;
    if (c0 >= MIN_MATCH) {
      let delta = ((est - this.yawDeg + 540) % 360) - 180;
      if (!jumped && Math.abs(delta) < LOCAL_DEG) delta *= 0.5; // плавно, без рывков
      this.yawDeg = ((this.yawDeg + delta + 540) % 360) - 180;
    }
    return { match: c0, frameMatch: ncc[wrap(best)], jumped };

  }
}
