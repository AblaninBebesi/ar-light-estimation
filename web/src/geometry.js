// Общие геометрические соглашения проекта (см. PLAN.md, «Соглашения о координатах»).
// Матрицы WebXR — 4×4, хранятся по столбцам (column-major), как Float32Array(16).
// Камера смотрит вдоль −z, ось y вверх. Координаты изображения: начало в левом верхнем углу, v вниз.

/** Внутренние параметры камеры из проекционной матрицы для изображения W×H. */
export function intrinsicsFromProjection(P, W, H) {
  return {
    fx: (P[0] * W) / 2,
    fy: (P[5] * H) / 2,
    cx: ((1 - P[8]) * W) / 2,
    cy: ((1 + P[9]) * H) / 2,
    W,
    H,
  };
}

/** Горизонтальный и вертикальный угол обзора в градусах. */
export function fovDeg(K) {
  return {
    h: (2 * Math.atan(K.W / (2 * K.fx)) * 180) / Math.PI,
    v: (2 * Math.atan(K.H / (2 * K.fy)) * 180) / Math.PI,
  };
}

/** Применить матрицу 4×4 (column-major) к точке [x, y, z]. */
export function transformPoint(M, p) {
  const [x, y, z] = p;
  return [
    M[0] * x + M[4] * y + M[8] * z + M[12],
    M[1] * x + M[5] * y + M[9] * z + M[13],
    M[2] * x + M[6] * y + M[10] * z + M[14],
  ];
}

/** Проекция точки в системе камеры через внутренние параметры. null — точка позади камеры. */
export function projectWithIntrinsics(K, Xc) {
  if (Xc[2] >= 0) return null;
  const d = -Xc[2];
  return [K.cx + (K.fx * Xc[0]) / d, K.cy - (K.fy * Xc[1]) / d];
}

/** Та же проекция через полную матрицу P — для сверки с projectWithIntrinsics. */
export function projectWithMatrix(P, Xc, W, H) {
  const [x, y, z] = Xc;
  const cx = P[0] * x + P[4] * y + P[8] * z + P[12];
  const cy = P[1] * x + P[5] * y + P[9] * z + P[13];
  const cw = P[3] * x + P[7] * y + P[11] * z + P[15];
  if (cw <= 0) return null;
  return [((cx / cw + 1) / 2) * W, ((1 - cy / cw) / 2) * H];
}
