// Сравнение на странице предпросмотра: три одинаковые пары кресел на фоне снятой комнаты, освещённые
//   • нейросетью — по ОДНОМУ кадру камеры (nn/lightnet, предсказания — data/sessions/<id>/out/nn_predictions.json),
//   • нашим измерением — по всей HDR-панораме (lights.json, проект по компьютерному зрению),
//   • ARCore — его оценкой из того же кадра (масштаб подогнан: у ARCore свои единицы, сравниваем «форму» света).
// Свет модели и ARCore переведён в систему координат и единицы измеренного (nn/lightnet/export_demo.py),
// поэтому все три рисует один и тот же Viewer.
import * as THREE from 'three';
import { Viewer } from './viewer.js';

/** Свет из предсказания — в формате lights.json: фон (гармоники) + один направленный источник. */
function lightsFrom(measured, p) {
  const sh = p.sh9_rgb;
  // освещённость пола (нормаль вверх) от гармоник — как sh_irradiance в cv/pipeline/params.py
  const up = [0, 1, 2].map((c) => 0.886227 * sh[0][c] + 1.023328 * sh[1][c] - 0.247708 * sh[6][c] - 0.429043 * sh[8][c]);
  return { ...measured, lights: [p.light], ambient: { ...measured.ambient, sh9_rgb: sh, irradiance_up_rgb: up } };
}

export class NnCompare {
  constructor(renderer) {
    this.renderer = renderer;
    this.items = [];
    this.preds = null;
    this.idx = 0;
  }

  /** Загрузить предсказания съёмки и построить две дополнительные сцены (модель, ARCore). */
  async load(sessionId, res, placement) {
    this.dispose();
    this.res = res;
    this.sessionId = sessionId;
    this.preds = await fetch(`/data/sessions/${encodeURIComponent(sessionId)}/out/nn_predictions.json`, { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (!this.preds?.frames?.length) return false;
    for (const kind of ['model', 'arcore']) {
      const scene = new THREE.Scene();
      scene.background = res.fullTex;
      const viewer = new Viewer(this.renderer, scene, { ...res, lights: lightsFrom(res.lights, this.preds.frames[0][kind]) });
      viewer.placeAt(placement.matrix, placement.faceTo);
      this.items.push({ kind, scene, viewer });
    }
    this.setFrame(this.typicalFrame());
    return true;
  }

  /** Типичный кадр для начала: камера смотрит вперёд (наклон до ±25°), ошибка модели — около медианной. */
  typicalFrame() {
    const fr = this.preds.frames.map((f, i) => ({ i, f })).filter(({ f }) => Math.abs(f.pitch_deg) < 25 && f.dir_err_model_deg != null);
    if (!fr.length) return Math.floor(this.preds.frames.length / 2);
    const errs = fr.map(({ f }) => f.dir_err_model_deg).sort((a, b) => a - b);
    const med = errs[errs.length >> 1];
    return fr.reduce((best, x) => (Math.abs(x.f.dir_err_model_deg - med) < Math.abs(best.f.dir_err_model_deg - med) ? x : best)).i;
  }

  get frame() {
    return this.preds?.frames[this.idx];
  }

  setFrame(i) {
    if (!this.preds) return;
    this.idx = Math.max(0, Math.min(this.preds.frames.length - 1, i));
    const f = this.frame;
    for (const it of this.items) it.viewer.setLights({ ...this.res, lights: lightsFrom(this.res.lights, f[it.kind]) });
  }

  setExposure(log2) {
    for (const it of this.items) it.viewer.setExposure(log2);
  }

  setMarkers(on) {
    for (const it of this.items) {
      it.viewer.markersVisible = on;
      it.viewer.applyMode();
    }
  }

  scene(kind) {
    return this.items.find((it) => it.kind === kind)?.scene;
  }

  dispose() {
    for (const it of this.items) it.viewer.reflection?.dispose();
    this.items = [];
    this.preds = null;
  }
}
