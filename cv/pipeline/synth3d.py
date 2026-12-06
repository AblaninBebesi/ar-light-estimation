"""Синтетическая 3D-комната (коробка) с лампами в известных местах — для проверки этапа 4.

В отличие от pipeline.synth (панорама «на бесконечности»), здесь кадры рендерятся лучами из настоящей
позиции камеры: есть параллакс, лампы на потолке на известной высоте. Сессия пишется в том же формате,
что и веб-захват; масштаб — 1 единица = 1 м (arcoreUnitsPerMeter = 1).

    python -m pipeline.synth3d ../data/sessions/synthetic-room [--pos-jitter 0.12]

Истина: out/true_lights_3d.json (позиции ламп), out/true_lights.json (направления из центра съёмки).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import projection_from_intrinsics, unproject_pixels
from .synth import TABLET_K, look_rotation, scan_plan

ROOM = {"x": (-2.0, 2.0), "z": (-2.5, 2.5), "height": 2.7}
# Лампы: (x, z, радиус диска, м; насколько висит ниже потолка, м; сила света I).
# Освещённость от лампы E = I·cos θ / d², яркость поверхности = альбедо/π · (E + AMBIENT).
LAMPS_3D = [(0.8, -1.0, 0.06, 0.15, 4.0), (-1.0, 1.2, 0.08, 0.10, 2.5)]
AMBIENT = 0.6  # равномерная «отражённая» освещённость
FACE_NORMALS = np.array([(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)], float)


def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lamp_position(lamp) -> np.ndarray:
    lx, lz, r, drop, I = lamp
    return np.array([lx, ROOM["height"] - drop, lz])


def render_box(origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Цвет (линейный, HDR) по лучам из origin в направлениях dirs (N×3): стены, пол, потолок с прямым
    освещением от ламп (без теней — коробка выпуклая) и сами лампы — светящиеся диски под потолком."""
    (x0, x1), (z0, z1), H = ROOM["x"], ROOM["z"], ROOM["height"]
    n = len(dirs)
    t_best = np.full(n, np.inf)
    face = np.full(n, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for fid, (axis, val) in enumerate([(0, x0), (0, x1), (2, z0), (2, z1), (1, 0.0), (1, H)]):
            t = (val - origin[axis]) / dirs[:, axis]
            p = origin + t[:, None] * dirs
            ok = (t > 1e-6) & (p[:, 0] >= x0 - 1e-6) & (p[:, 0] <= x1 + 1e-6) & (p[:, 2] >= z0 - 1e-6) & (p[:, 2] <= z1 + 1e-6) \
                & (p[:, 1] >= -1e-6) & (p[:, 1] <= H + 1e-6) & (t < t_best)
            t_best[ok], face[ok] = t[ok], fid
        lamp_hit = np.full(n, -1)
        for li, lamp in enumerate(LAMPS_3D):
            P = lamp_position(lamp)
            t = (P[1] - origin[1]) / dirs[:, 1]
            q = origin + t[:, None] * dirs
            ok = (t > 1e-6) & (t < t_best) & (np.hypot(q[:, 0] - P[0], q[:, 2] - P[2]) < lamp[2])
            t_best[ok], lamp_hit[ok] = t[ok], li
    p = origin + t_best[:, None] * dirs
    srgb = np.zeros((n, 3))
    wall_colors = [(0.75, 0.55, 0.45), (0.45, 0.6, 0.75), (0.6, 0.72, 0.5), (0.78, 0.72, 0.5)]
    for fid in range(4):
        m = face == fid
        u = p[m, 2] if fid < 2 else p[m, 0]
        v = p[m, 1]
        # узор: сетка 25 см + плавные пятна — чтобы было на что смотреть
        pattern = 0.85 + 0.15 * np.sin(7 * u) * np.cos(5 * v)
        grid = (np.abs(((u + 0.125) % 0.25) - 0.125) < 0.006) | (np.abs(((v + 0.125) % 0.25) - 0.125) < 0.006)
        srgb[m] = np.array(wall_colors[fid]) * pattern[:, None]
        srgb[np.nonzero(m)[0][grid]] *= 0.4
    m = face == 4  # пол — шахматка 50 см
    checker = ((np.floor(p[m, 0] / 0.5) + np.floor(p[m, 2] / 0.5)) % 2 == 0)
    srgb[m] = np.where(checker[:, None], [0.42, 0.33, 0.25], [0.25, 0.2, 0.15])
    m = face == 5  # потолок
    srgb[m] = 0.85
    albedo = _srgb_to_linear(srgb)
    # освещённость от ламп: E = I · max(0, n·(P − p)) / d³
    E = np.full(n, AMBIENT)
    nrm = FACE_NORMALS[np.clip(face, 0, 5)]
    for lamp in LAMPS_3D:
        v = lamp_position(lamp) - p
        d = np.linalg.norm(v, axis=1)
        E += lamp[4] * np.maximum(0, (nrm * v).sum(1)) / np.maximum(d, 1e-3) ** 3
    lin = albedo / np.pi * E[:, None]
    for li, lamp in enumerate(LAMPS_3D):
        lin[lamp_hit == li] = lamp[4] / (np.pi * lamp[2] ** 2)  # яркость диска, согласованная с силой света
    return lin.astype(np.float32)


def make_room_session(out_dir: Path, pos_jitter_m: float = 0.12, seed: int = 0, center=(0.3, 1.3, 0.2),
                      exposure_jitter_stops: float = 0.2) -> dict:
    rng = np.random.default_rng(seed)
    K = TABLET_K
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    (out_dir / "out").mkdir(exist_ok=True)
    proj = projection_from_intrinsics(K)
    jj, ii = np.meshgrid(np.arange(K.W) + 0.5, np.arange(K.H) + 0.5)
    # плотный обход, как у настоящей съёмки (300+ кадров): ряды через 15°, соседние кадры перекрываются на 70 %
    hfov = np.degrees(2 * np.arctan(K.W / (2 * K.fx)))
    plan = []
    for pitch in range(-60, 86, 15):
        n_row = max(3, int(np.ceil(360 * np.cos(np.radians(pitch)) / (hfov * 0.3))))
        plan += [(360 * i / n_row + 7 * pitch, pitch) for i in range(n_row)]
    # камера движется плавно (как в руках): сумма медленных синусоид по каждой оси, ст. откл. ≈ pos_jitter_m
    t = np.linspace(0, 1, len(plan))
    offsets = np.zeros((len(plan), 3))
    for axis in range(3):
        for freq in (1.0, 2.3, 3.7):
            offsets[:, axis] += np.sin(2 * np.pi * (freq * t + rng.random()))
    offsets *= pos_jitter_m / max(offsets.std(axis=0).mean(), 1e-9)
    frames, positions, true_gains = [], [], {}
    for n, (yaw, pitch) in enumerate(plan, 1):
        R = look_rotation(yaw + rng.normal(0, 3), np.clip(pitch + rng.normal(0, 3), -89, 89), rng.normal(0, 3))
        pos = np.array(center) + offsets[n - 1]
        d = unproject_pixels(jj.ravel(), ii.ravel(), R, K)
        lin = render_box(pos, d).reshape(K.H, K.W, 3)
        med = float(np.median(lin @ np.array([0.2126, 0.7152, 0.0722])))
        gain = 0.18 / max(med, 1e-6) * 2.0 ** rng.normal(0, exposure_jitter_stops)  # автоэкспозиция
        true_gains[str(n)] = float(np.log2(gain))
        x = np.clip(lin * gain, 0, 1)
        srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
        name = f"frames/{n:06d}.jpg"
        cv2.imwrite(str(out_dir / name), (srgb * 255 + 0.5).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, pos
        frames.append({"n": n, "file": name, "t": n * 300.0, "w": K.W, "h": K.H, "cameraWidth": K.W * 2,
                       "cameraHeight": K.H * 2, "pose": M.T.reshape(-1).tolist(), "proj": proj, "angularSpeed": 5.0, "light": None})
        positions.append(pos)
    (x0, x1), (z0, z1) = ROOM["x"], ROOM["z"]
    floor = [[float(rng.uniform(x0 + 0.3, x1 - 0.3)), 0.0, float(rng.uniform(z0 + 0.3, z1 - 0.3))] for _ in range(60)]
    session = {"version": 1, "id": out_dir.name, "room": "synthetic-3d", "synthetic": True, "arcoreUnitsPerMeter": 1.0,
               "referenceSpace": "local-floor", "frames": frames, "floorSamples": floor, "floorY": 0.0, "planes": [],
               "conventions": "3D-коробка pipeline.synth3d; 1 единица = 1 м"}
    (out_dir / "session.json").write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")
    c = np.mean(positions, axis=0)
    truth3d, truth_dir = [], []
    for k, lamp in enumerate(LAMPS_3D, 1):
        p = lamp_position(lamp)
        name = f"лампа {k} ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
        truth3d.append({"name": name, "position": p.tolist(), "radius_m": lamp[2], "drop_m": lamp[3], "intensity": lamp[4]})
        d = (p - c) / np.linalg.norm(p - c)
        truth_dir.append({"name": name, "direction": d.tolist()})
    # единицы панорамы = истинная яркость × 2^(среднее log₂ усиления кадров) — для сравнения интенсивностей
    scale = 2.0 ** float(np.mean(list(true_gains.values())))
    (out_dir / "out" / "true_lights_3d.json").write_text(json.dumps(truth3d, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "out" / "true_lights.json").write_text(json.dumps(truth_dir, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "out" / "true_scene.json").write_text(json.dumps(
        {"panorama_units_per_true_radiance": scale, "ambient_irradiance": AMBIENT, "ceiling_albedo": 0.69,
         "ceiling_height": ROOM["height"]}, indent=1), encoding="utf-8")
    return session


def main(argv=None):
    ap = argparse.ArgumentParser(description="Синтетическая 3D-комната для проверки этапа 4")
    ap.add_argument("out", type=Path)
    ap.add_argument("--pos-jitter", type=float, default=0.12, help="разброс позиции камеры (ст. откл.), м")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    s = make_room_session(args.out, args.pos_jitter, args.seed)
    print(f"Синтетическая 3D-комната: {len(s['frames'])} кадров, разброс камеры {args.pos_jitter} м → {args.out}")


if __name__ == "__main__":
    main()
