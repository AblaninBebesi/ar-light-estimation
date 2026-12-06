"""Геометрические соглашения проекта — те же, что в web/src/geometry.js (PLAN.md, «Соглашения о координатах»).

* Матрицы WebXR приходят как 16 чисел по столбцам (column-major).
* Камера смотрит вдоль −z, ось y вверх. В изображении начало — левый верхний угол, v вниз.
* Панорама equirectangular W×H: долгота λ ∈ [−π, π) слева направо, широта φ от +π/2 (верх) до −π/2 (низ),
  направление d = (cos φ·sin λ, sin φ, −cos φ·cos λ).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    W: int
    H: int

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @property
    def fov_deg(self) -> tuple[float, float]:
        return (
            float(np.degrees(2 * np.arctan(self.W / (2 * self.fx)))),
            float(np.degrees(2 * np.arctan(self.H / (2 * self.fy)))),
        )


def mat4(values16) -> np.ndarray:
    """16 чисел WebXR (по столбцам) → обычная матрица 4×4."""
    return np.asarray(values16, dtype=np.float64).reshape(4, 4).T


def intrinsics_from_projection(proj16, W: int, H: int) -> Intrinsics:
    P = np.asarray(proj16, dtype=np.float64)
    return Intrinsics(fx=P[0] * W / 2, fy=P[5] * H / 2, cx=(1 - P[8]) * W / 2, cy=(1 + P[9]) * H / 2, W=W, H=H)


def projection_from_intrinsics(K: Intrinsics, near: float = 0.1, far: float = 100.0) -> list[float]:
    """Обратная операция — для синтетических сессий. Возвращает 16 чисел по столбцам."""
    P = np.zeros((4, 4))
    P[0, 0] = 2 * K.fx / K.W
    P[1, 1] = 2 * K.fy / K.H
    P[0, 2] = 1 - 2 * K.cx / K.W
    P[1, 2] = 2 * K.cy / K.H - 1
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2 * far * near / (far - near)
    P[3, 2] = -1
    return P.T.reshape(-1).tolist()


# ---------- equirectangular ----------

def equirect_angles(W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Долгота и широта центров пикселей панорамы (массивы H×W)."""
    lam = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    phi = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    return np.meshgrid(lam, phi)


def dirs_from_angles(lam: np.ndarray, phi: np.ndarray) -> np.ndarray:
    c = np.cos(phi)
    return np.stack([c * np.sin(lam), np.sin(phi), -c * np.cos(lam)], axis=-1)


def equirect_dirs(W: int, H: int, dtype=np.float32) -> np.ndarray:
    """Единичные направления центров пикселей панорамы, массив H×W×3."""
    lam, phi = equirect_angles(W, H)
    return dirs_from_angles(lam, phi).astype(dtype)


def dirs_to_equirect(d: np.ndarray, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Направления (…×3) → координаты в пикселях панорамы (x, y), центры пикселей в +0.5."""
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    lam = np.arctan2(d[..., 0], -d[..., 2])
    phi = np.arcsin(np.clip(d[..., 1], -1, 1))
    x = (lam + np.pi) / (2 * np.pi) * W
    y = (np.pi / 2 - phi) / np.pi * H
    return x, y


def solid_angle_map(W: int, H: int) -> np.ndarray:
    """Телесный угол каждого пикселя панорамы (H×W), сумма ≈ 4π."""
    _, phi = equirect_angles(W, H)
    return (2 * np.pi / W) * (np.pi / H) * np.cos(phi)


# ---------- камера ----------

def project_dirs(d_world: np.ndarray, R_cw: np.ndarray, K: Intrinsics):
    """Проекция бесконечно удалённых направлений (N×3, мир) в кадр.

    R_cw — поворот камера → мир (левый верхний блок 3×3 позы). Возвращает u, v, valid.
    """
    Xc = d_world @ R_cw  # = (R_cwᵀ · d)ᵀ
    z = -Xc[:, 2]
    valid = z > 1e-6
    zs = np.where(valid, z, 1.0)
    u = K.cx + K.fx * Xc[:, 0] / zs
    v = K.cy - K.fy * Xc[:, 1] / zs
    return u, v, valid


def unproject_pixels(u: np.ndarray, v: np.ndarray, R_cw: np.ndarray, K: Intrinsics) -> np.ndarray:
    """Пиксели кадра → единичные направления в мире (N×3)."""
    x = (u - K.cx) / K.fx
    y = -(v - K.cy) / K.fy
    rays = np.stack([x, y, -np.ones_like(x)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays @ R_cw.T
