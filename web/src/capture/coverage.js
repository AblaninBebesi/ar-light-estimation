// Карта покрытия сферы направлений: какие направления уже сняты.
// Сетка equirectangular w×h с тем же соглашением, что и панорама (PLAN.md):
//   долгота λ ∈ [−π, π) слева направо, широта φ от +π/2 (верх) до −π/2 (низ),
//   d = (cos φ·sin λ, sin φ, −cos φ·cos λ).

export class Coverage {
  constructor(w = 120, h = 60) {
    this.w = w;
    this.h = h;
    this.dirs = new Float32Array(w * h * 3);
    this.lat = new Float32Array(w * h);
    this.cellWeight = new Float32Array(w * h); // ∝ телесному углу ячейки
    for (let y = 0; y < h; y++) {
      const phi = Math.PI / 2 - ((y + 0.5) / h) * Math.PI;
      for (let x = 0; x < w; x++) {
        const lam = ((x + 0.5) / w) * 2 * Math.PI - Math.PI;
        const i = y * w + x;
        this.dirs[3 * i] = Math.cos(phi) * Math.sin(lam);
        this.dirs[3 * i + 1] = Math.sin(phi);
        this.dirs[3 * i + 2] = -Math.cos(phi) * Math.cos(lam);
        this.lat[i] = (phi * 180) / Math.PI;
        this.cellWeight[i] = Math.cos(phi);
      }
    }
    this.counts = new Uint16Array(w * h);
    this.view = new Uint8Array(w * h);
    this.image = null;
  }

  /**
   * Отметить в mask ячейки, попадающие в кадр.
   * M — поза камеры (камера → мир, column-major), K — внутренние параметры для кадра K.W×K.H.
   * Позицию камеры не учитываем: направления считаем бесконечно удалёнными.
   */
  cellsInView(M, K, mask) {
    mask.fill(0);
    const { dirs } = this;
    let n = 0;
    for (let i = 0; i < mask.length; i++) {
      const dx = dirs[3 * i], dy = dirs[3 * i + 1], dz = dirs[3 * i + 2];
      // Xc = Rᵀ·d: скалярные произведения с осями камеры (столбцы M)
      const x = M[0] * dx + M[1] * dy + M[2] * dz;
      const y = M[4] * dx + M[5] * dy + M[6] * dz;
      const z = M[8] * dx + M[9] * dy + M[10] * dz;
      if (z >= -1e-6) continue;
      const u = K.cx + (K.fx * x) / -z;
      const v = K.cy - (K.fy * y) / -z;
      if (u >= 0 && u < K.W && v >= 0 && v < K.H) {
        mask[i] = 1;
        n++;
      }
    }
    return n;
  }

  addFrame(M, K) {
    const mask = new Uint8Array(this.counts.length);
    this.cellsInView(M, K, mask);
    for (let i = 0; i < mask.length; i++) if (mask[i] && this.counts[i] < 65535) this.counts[i]++;
  }

  setCurrentView(M, K) {
    if (M && K) this.cellsInView(M, K, this.view);
    else this.view.fill(0);
  }

  /** Доля покрытой сферы (по телесному углу) — всего, потолок (φ > 40°), пол (φ < −40°). */
  stats() {
    const acc = { all: [0, 0], ceiling: [0, 0], floor: [0, 0], middle: [0, 0] };
    for (let i = 0; i < this.counts.length; i++) {
      const wgt = this.cellWeight[i];
      const hit = this.counts[i] > 0 ? wgt : 0;
      const zone = this.lat[i] > 40 ? 'ceiling' : this.lat[i] < -40 ? 'floor' : 'middle';
      acc.all[0] += hit;
      acc.all[1] += wgt;
      acc[zone][0] += hit;
      acc[zone][1] += wgt;
    }
    const pct = ([a, b]) => Math.round((100 * a) / b);
    return { all: pct(acc.all), ceiling: pct(acc.ceiling), floor: pct(acc.floor), middle: pct(acc.middle) };
  }

  draw(ctx) {
    const { w, h } = this;
    if (ctx.canvas.width !== w || ctx.canvas.height !== h) {
      ctx.canvas.width = w;
      ctx.canvas.height = h;
    }
    if (!this.image) this.image = ctx.createImageData(w, h);
    const d = this.image.data;
    for (let i = 0; i < this.counts.length; i++) {
      const c = this.counts[i];
      // не снято — тёмно-красный, 1 кадр — тусклый, 2+ — яркий зелёный
      let r = 70, g = 20, b = 20;
      if (c === 1) [r, g, b] = [40, 110, 60];
      else if (c >= 2) [r, g, b] = [70, 200, 110];
      if (this.view[i]) {
        r = Math.min(255, r + 120);
        g = Math.min(255, g + 120);
        b = Math.min(255, b + 120);
      }
      d[4 * i] = r;
      d[4 * i + 1] = g;
      d[4 * i + 2] = b;
      d[4 * i + 3] = 255;
    }
    ctx.putImageData(this.image, 0, 0);
    // линии широты ±40° (границы зон потолка и пола) и горизонт
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 0.5;
    for (const lat of [40, 0, -40]) {
      const y = ((90 - lat) / 180) * h;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
  }
}
