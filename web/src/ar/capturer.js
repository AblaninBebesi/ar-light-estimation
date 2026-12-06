// Съёмка окружения внутри AR-сессии на three.js: отбор кадров, чтение кадра камеры, отправка на ПК,
// карта покрытия, точки пола (hit-test), плоскости, оценка света ARCore. Логика — как в capture.html (этап 1).
import { ARCORE_UNITS_PER_METER } from '../device.js';
import { intrinsicsFromProjection } from '../geometry.js';
import { rowsToImageData } from '../xr/camera-reader.js';
import { Coverage } from '../capture/coverage.js';

export const CAPTURE_CFG = {
  frameLongSide: 864,
  minIntervalMs: 300,
  minRotationDeg: 4,
  maxIdleMs: 2000,
  maxAngularSpeedDeg: 25,
  maxFrames: 400,
  maxPendingUploads: 8,
  jpegQuality: 0.92,
  driftWarnMeters: 0.15,
};

const r = (x, d = 3) => Math.round(x * 10 ** d) / 10 ** d;
export const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : null;
};

function quatAngleDeg(a, b) {
  const dot = Math.abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
  return (2 * Math.acos(Math.min(1, dot)) * 180) / Math.PI;
}

function encodeJpeg(imageData, quality) {
  const canvas = new OffscreenCanvas(imageData.width, imageData.height);
  canvas.getContext('2d').putImageData(imageData, 0, 0);
  return canvas.convertToBlob({ type: 'image/jpeg', quality });
}

export class Capturer {
  constructor({ glBinding, reader, uploader, cfg = CAPTURE_CFG }) {
    this.glBinding = glBinding;
    this.reader = reader;
    this.uploader = uploader;
    this.cfg = cfg;
    this.coverage = new Coverage(120, 60);
    this.frames = [];
    this.floorSamples = [];
    this.planes = [];
    this.st = { xrFrames: 0, noPose: 0, emulated: 0, skippedFast: 0, skippedBacklog: 0, encodeErrors: 0 };
    this.capturing = true;
    this.prevQ = null;
    this.prevT = null;
    this.speed = 0;
    this.lastCap = null;
    this.startPos = null;
    this.drift = 0;
    this.maxDrift = 0;
    this.lastPlanesT = -1e9;
    this.latestLight = null;
    this.tracking = 'нет';
    this.t0 = performance.now();
  }

  get floorY() {
    return this.floorSamples.length ? median(this.floorSamples.map((p) => p[1])) : null;
  }

  /** Вызывается в каждом XR-кадре во время съёмки. Возвращает true, если трогали GL (нужен renderer.resetState()). */
  onFrame(t, frame, refSpace, { hitPose, lightProbe }) {
    this.st.xrFrames++;
    let touchedGl = false;
    if (t - this.lastPlanesT > 2000) {
      this.lastPlanesT = t;
      this.planes = collectPlanes(frame, refSpace);
    }
    const pose = frame.getViewerPose(refSpace);
    if (!pose) {
      this.st.noPose++;
      this.tracking = 'потеряно';
      this.prevQ = null;
      return false;
    }
    this.tracking = pose.emulatedPosition ? 'восстанавливается' : 'есть';
    const view = pose.views[0];
    const M = view.transform.matrix;
    const q = view.transform.orientation;
    const pos = view.transform.position;

    if (this.prevQ && t > this.prevT) {
      const inst = quatAngleDeg(this.prevQ, q) / ((t - this.prevT) / 1000);
      this.speed = 0.7 * this.speed + 0.3 * inst;
    }
    this.prevQ = { x: q.x, y: q.y, z: q.z, w: q.w };
    this.prevT = t;

    if (lightProbe) {
      const est = frame.getLightEstimate(lightProbe);
      if (est) {
        const d = est.primaryLightDirection;
        const i = est.primaryLightIntensity;
        const sh = est.sphericalHarmonicsCoefficients;
        this.latestLight = {
          direction: [r(d.x), r(d.y), r(d.z)],
          intensity: [r(i.x), r(i.y), r(i.z)],
          sh0: [r(sh[0], 4), r(sh[1], 4), r(sh[2], 4)],
        };
      }
    }

    // пол: попадание hit-test на горизонтальную поверхность ниже камеры (ось Y позы попадания — нормаль)
    if (hitPose) {
      const m = hitPose.transform.matrix;
      const p = hitPose.transform.position;
      if (m[5] > 0.9 && p.y < pos.y - 0.3 && this.floorSamples.length < 1000 && t - (this.lastFloorT ?? -1e9) > 250) {
        this.lastFloorT = t;
        this.floorSamples.push([r(p.x), r(p.y), r(p.z)]);
      }
    }

    const cam = view.camera;
    const K = cam ? intrinsicsFromProjection(view.projectionMatrix, cam.width, cam.height) : null;
    this.coverage.setCurrentView(M, K);
    if (this.startPos) {
      this.drift = Math.hypot(pos.x - this.startPos[0], pos.y - this.startPos[1], pos.z - this.startPos[2]);
      this.maxDrift = Math.max(this.maxDrift, this.drift);
    }

    const cfg = this.cfg;
    if (this.capturing && cam && this.frames.length < cfg.maxFrames) {
      const sinceT = this.lastCap ? t - this.lastCap.t : Infinity;
      const rot = this.lastCap ? quatAngleDeg(this.lastCap.q, q) : Infinity;
      if (sinceT >= cfg.minIntervalMs && (rot >= cfg.minRotationDeg || sinceT >= cfg.maxIdleMs)) {
        if (pose.emulatedPosition) this.st.emulated++;
        else if (this.speed > cfg.maxAngularSpeedDeg) this.st.skippedFast++;
        else if (this.uploader.pending > cfg.maxPendingUploads) this.st.skippedBacklog++;
        else {
          const scale = cfg.frameLongSide / Math.max(cam.width, cam.height);
          const fw = Math.round(cam.width * scale);
          const fh = Math.round(cam.height * scale);
          const img = this.reader.read(this.glBinding.getCameraImage(cam), fw, fh);
          touchedGl = true;
          const imageData = rowsToImageData(img);
          const n = this.frames.length + 1;
          this.frames.push({
            n,
            file: `frames/${String(n).padStart(6, '0')}.jpg`,
            t: r(t - this.t0, 1),
            w: fw,
            h: fh,
            cameraWidth: cam.width,
            cameraHeight: cam.height,
            pose: Array.from(M),
            proj: Array.from(view.projectionMatrix),
            angularSpeed: r(this.speed, 1),
            light: this.latestLight,
          });
          this.lastCap = { t, q: { x: q.x, y: q.y, z: q.z, w: q.w } };
          if (!this.startPos) this.startPos = [pos.x, pos.y, pos.z];
          this.coverage.addFrame(M, K);
          encodeJpeg(imageData, cfg.jpegQuality)
            .then((blob) => this.uploader.enqueue(n, blob))
            .catch(() => this.st.encodeErrors++);
        }
      }
    }
    return touchedGl;
  }

  /** Строки состояния и предупреждение для интерфейса. */
  statusLines() {
    const cs = this.coverage.stats();
    const fy = this.floorY;
    const driftCm = (100 * this.drift) / ARCORE_UNITS_PER_METER;
    const up = this.uploader;
    const lines = [
      [`Кадров: ${this.frames.length} · отправлено ${up.sent}${up.pending ? `, в очереди ${up.pending}` : ''}${up.failed ? `, ошибок ${up.failed}` : ''}`, up.failed ? 'bad' : ''],
      [`Покрытие: ${cs.all}% · потолок ${cs.ceiling}% · стены ${cs.middle}% · пол ${cs.floor}%`, cs.ceiling < 50 ? 'warn' : 'ok'],
      [`Поворот: ${this.speed.toFixed(0)}°/с`, this.speed > this.cfg.maxAngularSpeedDeg ? 'bad' : 'ok'],
      [`Смещение от точки старта: ${driftCm.toFixed(0)} см`, this.drift / ARCORE_UNITS_PER_METER > this.cfg.driftWarnMeters ? 'bad' : 'ok'],
      [fy == null ? 'Пол: не найден — наведите кружок на пол' : `Пол: найден, y = ${fy.toFixed(2)} (${this.floorSamples.length} точек)`, fy == null ? 'warn' : 'ok'],
      [`Отслеживание: ${this.tracking}${this.capturing ? '' : ' · ПАУЗА'}`, this.tracking === 'есть' ? 'ok' : 'bad'],
    ];
    let warning = '';
    if (this.tracking !== 'есть') warning = 'Отслеживание потеряно — поводите планшетом медленно';
    else if (this.speed > this.cfg.maxAngularSpeedDeg) warning = 'Медленнее!';
    else if (this.drift / ARCORE_UNITS_PER_METER > this.cfg.driftWarnMeters) warning = 'Вращайтесь на месте — вернитесь к точке старта';
    else if (this.frames.length >= this.cfg.maxFrames) warning = 'Достаточно кадров — нажмите «Готово»';
    return { lines, warning };
  }

  sessionJson(meta, refSpaceName, enabledFeatures) {
    const cs = this.coverage.stats();
    return {
      version: 1,
      ...meta,
      finishedAt: new Date().toISOString(),
      referenceSpace: refSpaceName,
      enabledFeatures,
      conventions: 'pose/proj — column-major 4×4 из WebXR; камера смотрит вдоль −z, y вверх; кадр уже перевёрнут в нормальную ориентацию (строка 0 — верх)',
      frames: this.frames,
      floorSamples: this.floorSamples,
      floorY: this.floorY,
      planes: this.planes,
      stats: {
        ...this.st,
        captured: this.frames.length,
        durationSec: r((performance.now() - this.t0) / 1000, 1),
        coverage: cs,
        maxDriftMeters: r(this.maxDrift / ARCORE_UNITS_PER_METER),
      },
      coverageGrid: { w: this.coverage.w, h: this.coverage.h, counts: Array.from(this.coverage.counts) },
    };
  }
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
