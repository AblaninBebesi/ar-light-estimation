"""Синтетическая сессия: «снимаем» известную панораму виртуальной камерой с параметрами планшета.

Сессия пишется в том же формате, что и веб-захват (session.json + frames/*.jpg), поэтому весь конвейер
можно проверять без планшета, а правильный ответ известен.

    python -m pipeline.synth ../data/sessions/synthetic [--source pano.jpg] [--check]

--check сразу собирает панораму и сравнивает её с исходной.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import (
    Intrinsics,
    dirs_to_equirect,
    equirect_angles,
    projection_from_intrinsics,
    unproject_pixels,
)

# Как у Galaxy Tab A8 в альбомной ориентации, кадр уменьшен до 864×540 (fx = 1301,2 / 2)
TABLET_K = Intrinsics(fx=650.6, fy=650.6, cx=432.0, cy=270.0, W=864, H=540)


def procedural_equirect(W: int = 2048) -> np.ndarray:
    """Тестовая «комната»: цветные стены с сеткой через 15°, светлый потолок с лампами, окно, тёмный пол."""
    H = W // 2
    lam, phi = equirect_angles(W, H)
    lat, lon = np.degrees(phi), np.degrees(lam)
    hue = (lon + 180) / 360
    rgb = np.stack(
        [0.45 + 0.25 * np.sin(2 * np.pi * hue), 0.45 + 0.25 * np.sin(2 * np.pi * (hue + 1 / 3)), 0.45 + 0.25 * np.sin(2 * np.pi * (hue + 2 / 3))],
        axis=-1,
    )
    rgb[lat > 45] = 0.85  # потолок
    rgb[lat < -35] = [0.35, 0.28, 0.22]  # пол
    # шахматка на полу — видно, совпадают ли кадры
    checker = ((np.floor(lon / 10) + np.floor(lat / 10)) % 2 == 0) & (lat < -35)
    rgb[checker] *= 0.6
    # сетка через 15°
    grid = (np.abs(((lon + 7.5) % 15) - 7.5) < 0.25) | (np.abs(((lat + 7.5) % 15) - 7.5) < 0.25)
    rgb[grid] *= 0.35
    # окно у горизонта
    rgb[_window_mask(lon, lat)] = [0.75, 0.85, 1.0]
    # лампы на потолке
    for lo, la, r in LAMPS:
        rgb[_lamp_mask(lon, lat, lo, la, r)] = 1.0
    return rgb.astype(np.float32)


# Лампы синтетической комнаты: (долгота, широта, угловой радиус), градусы; окно — долгота 82…118°, широта −5…30°
LAMPS = [(-120, 70, 2.5), (0, 65, 2.0), (60, 75, 3.0)]


def _lamp_mask(lon, lat, lo, la, r):
    return np.hypot((lon - lo) * np.cos(np.radians(la)), lat - la) < r


def _window_mask(lon, lat):
    return (np.abs(lon - 100) < 18) & (lat > -5) & (lat < 30)


def procedural_hdr(W: int = 2048, lamp_stops: float = 6.0, window_stops: float = 2.0):
    """Та же комната, но в линейных HDR-единицах: лампы в 2^lamp_stops раз ярче белого, окно — в 2^window_stops.
    Возвращает (изображение, список истинных источников для проверки этапа 3)."""
    from .geometry import dirs_from_angles
    from .radiometry import srgb_to_linear

    H = W // 2
    lin = srgb_to_linear(procedural_equirect(W)).astype(np.float32)
    lam, phi = equirect_angles(W, H)
    lat, lon = np.degrees(phi), np.degrees(lam)
    lin[_window_mask(lon, lat)] *= 2.0**window_stops
    truth = []
    for k, (lo, la, r) in enumerate(LAMPS, 1):
        lin[_lamp_mask(lon, lat, lo, la, r)] *= 2.0**lamp_stops
        d = dirs_from_angles(np.radians(lo), np.radians(la))
        truth.append({"name": f"лампа {k} (долгота {lo}°, высота {la}°)", "direction": [float(x) for x in d], "radius_deg": r})
    d = dirs_from_angles(np.radians(100), np.radians(12.5))
    truth.append({"name": "окно (долгота 100°, высота 12,5°)", "direction": [float(x) for x in d], "kind": "window"})
    return lin, truth


def textured_equirect(W: int = 4096, seed: int = 1) -> np.ndarray:
    """Чёткая неповторяющаяся текстура (многомасштабный шум + случайные фигуры) — для проверки
    сопоставления кадров: на ней SIFT находит много однозначных особых точек."""
    rng = np.random.default_rng(seed)
    H = W // 2
    img = np.zeros((H, W, 3), np.float32)
    for scale, weight in [(512, 0.35), (128, 0.3), (32, 0.2), (8, 0.15)]:
        small = rng.random((H // scale + 2, W // scale + 2, 3)).astype(np.float32)
        img += weight * cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    for _ in range(600):
        color = tuple(float(c) for c in rng.random(3))
        cx, cy, r = int(rng.integers(0, W)), int(rng.integers(0, H)), int(rng.integers(4, 40))
        if rng.random() < 0.5:
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (cx - r, cy - r // 2), (cx + r, cy + r // 2), color, -1, cv2.LINE_AA)
    return np.clip(0.1 + 0.8 * (img - img.min()) / (img.max() - img.min()), 0, 1)


def look_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Поворот камера → мир: камера смотрит на (yaw = долгота, pitch = широта), горизонт ровный + крен."""
    lam, phi = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.cos(phi) * np.sin(lam), np.sin(phi), -np.cos(phi) * np.cos(lam)])
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    if np.linalg.norm(right) < 1e-6:  # смотрим строго вверх/вниз
        right = np.array([np.cos(lam), 0.0, np.sin(lam)])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.stack([right, up, -fwd], axis=1)
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    roll = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return R @ roll


def scan_plan(K: Intrinsics, overlap: float = 0.35) -> list[tuple[float, float]]:
    """Ряды по широте, в каждом — столько кадров, чтобы соседние перекрывались."""
    hfov = np.degrees(2 * np.arctan(K.W / (2 * K.fx)))
    plan = []
    for pitch in [-60, -30, 0, 30, 60, 85]:
        n = max(3, int(np.ceil(360 * np.cos(np.radians(pitch)) / (hfov * (1 - overlap)))))
        plan += [(360 * k / n, pitch) for k in range(n)]
    return plan


def render_frame(source: np.ndarray, R: np.ndarray, K: Intrinsics) -> np.ndarray:
    H, W = source.shape[:2]
    jj, ii = np.meshgrid(np.arange(K.W) + 0.5, np.arange(K.H) + 0.5)
    d = unproject_pixels(jj.ravel(), ii.ravel(), R, K)
    x, y = dirs_to_equirect(d, W, H)
    mapx = (x - 0.5).reshape(K.H, K.W).astype(np.float32)
    mapy = np.clip(y - 0.5, 0, H - 1).reshape(K.H, K.W).astype(np.float32)
    return cv2.remap(source, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _rot_y(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _small_rotation(rng: np.random.Generator, sigma_deg: float) -> np.ndarray:
    w = np.radians(rng.normal(0, sigma_deg, 3))
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def make_session(out_dir: Path, source: np.ndarray, K: Intrinsics = TABLET_K, seed: int = 0,
                 pos_jitter_m: float = 0.0, angle_jitter_deg: float = 3.0, exposure_jitter_stops: float = 0.0,
                 rot_noise_deg: float = 0.0, reset_yaws: tuple[float, ...] = (), linear_source: bool = False,
                 auto_exposure: bool = False, true_lights: list | None = None) -> dict:
    """reset_yaws — имитация сбросов карты ARCore: съёмка делится на len+1 равных кусков, у каждого
    следующего «записанная» ориентация повёрнута по курсу на очередное значение, а позиция прыгает на 2 м.
    rot_noise_deg — шум «записанной» ориентации каждого кадра. Истинные повороты — в out/true_rotations.json.
    linear_source — source в линейных HDR-единицах (может быть > 1); тогда кадр = sRGB(обрезка(усиление · source)).
    auto_exposure — усиление как у автоэкспозиции: медиана кадра → 0,18 (плюс разброс exposure_jitter_stops)."""
    rng = np.random.default_rng(seed)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    (out_dir / "out").mkdir(exist_ok=True)
    proj = projection_from_intrinsics(K)
    plan = scan_plan(K)
    bounds = [int(len(plan) * (k + 1) / (len(reset_yaws) + 1)) for k in range(len(reset_yaws))]
    frames, truth, gains = [], {}, {}
    for n, (yaw, pitch) in enumerate(plan, 1):
        R = look_rotation(
            yaw + rng.normal(0, angle_jitter_deg),
            np.clip(pitch + rng.normal(0, angle_jitter_deg), -89, 89),
            rng.normal(0, angle_jitter_deg),
        )
        seg = sum(n > b for b in bounds)
        offset = sum(reset_yaws[:seg])
        R_obs = _rot_y(offset) @ _small_rotation(rng, rot_noise_deg) @ R
        truth[str(n)] = R.tolist()
        M = np.eye(4)
        M[:3, :3] = R_obs
        M[:3, 3] = [2.0 * seg, 1.4, 0] + rng.normal(0, pos_jitter_m, 3)
        img = render_frame(source, R, K)
        if linear_source:
            noise = float(rng.normal(0, exposure_jitter_stops)) if exposure_jitter_stops else 0.0
            if auto_exposure:
                med = float(np.median(img @ np.array([0.2126, 0.7152, 0.0722], np.float32)))
                log2_gain = float(np.log2(0.18 / max(med, 1e-6))) + noise
            else:
                log2_gain = noise
            gains[str(n)] = log2_gain
            lin = np.clip(img * 2.0**log2_gain, 0, 1)
            img = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
        elif exposure_jitter_stops:
            # имитация автоэкспозиции: усиление в линейном пространстве, потом обратно в sRGB и обрезка
            log2_gain = float(rng.normal(0, exposure_jitter_stops))
            gains[str(n)] = log2_gain
            gain = 2**log2_gain
            lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4) * gain
            img = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0), 1 / 2.4) - 0.055)
        name = f"frames/{n:06d}.jpg"
        cv2.imwrite(str(out_dir / name), (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        frames.append({
            "n": n, "file": name, "t": n * 300.0, "w": K.W, "h": K.H,
            "cameraWidth": K.W * 2, "cameraHeight": K.H * 2,
            "pose": M.T.reshape(-1).tolist(), "proj": proj, "angularSpeed": 5.0, "light": None,
        })
    session = {
        "version": 1, "id": out_dir.name, "room": "synthetic", "synthetic": True,
        "arcoreUnitsPerMeter": 1.0, "referenceSpace": "local-floor", "frames": frames,
        "floorSamples": [], "floorY": 0.0, "planes": [],
        "conventions": "как у веб-захвата; кадры сгенерированы pipeline.synth из out/source.jpg",
    }
    (out_dir / "session.json").write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")
    (out_dir / "out" / "true_rotations.json").write_text(json.dumps(truth), encoding="utf-8")
    if gains:
        (out_dir / "out" / "true_gains.json").write_text(json.dumps(gains), encoding="utf-8")
    if true_lights:
        (out_dir / "out" / "true_lights.json").write_text(json.dumps(true_lights, ensure_ascii=False, indent=1), encoding="utf-8")
    preview = source
    if linear_source:
        np.save(out_dir / "out" / "source_linear.npy", source.astype(np.float32))
        lin = np.clip(source * 0.18 / max(float(np.median(source)), 1e-6), 0, 1)
        preview = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    cv2.imwrite(str(out_dir / "out" / "source.jpg"), (np.clip(preview, 0, 1) * 255 + 0.5).astype(np.uint8)[:, :, ::-1])
    return session


def compare(pano_rgb: np.ndarray, count: np.ndarray, source: np.ndarray) -> dict:
    """Насколько собранная панорама совпала с исходной (по покрытым пикселям)."""
    H, W = pano_rgb.shape[:2]
    src = cv2.resize(source, (W, H), interpolation=cv2.INTER_AREA)
    mask = count > 0
    err = np.abs(pano_rgb - src)[mask]
    mse = float(np.mean((pano_rgb - src)[mask] ** 2))
    return {
        "covered_pixels_percent": round(float(100 * mask.mean()), 1),
        "mean_abs_error": round(float(err.mean()), 4),
        "p99_abs_error": round(float(np.percentile(err.max(axis=1), 99)), 4),
        "psnr_db": round(float(10 * np.log10(1 / max(mse, 1e-12))), 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Синтетическая сессия для проверки конвейера")
    ap.add_argument("out", type=Path, help="папка новой сессии, например ../data/sessions/synthetic")
    ap.add_argument("--source", type=Path, help="своя equirect-панорама (jpg/png); по умолчанию — процедурная")
    ap.add_argument("--textured", action="store_true", help="чёткая случайная текстура вместо «комнаты» (для проверки pipeline.refine)")
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--pos-jitter", type=float, default=0.0, help="разброс позиции камеры, м (параллакс)")
    ap.add_argument("--exposure-jitter", type=float, default=0.0, help="разброс экспозиции кадров, ступеней")
    ap.add_argument("--rot-noise", type=float, default=0.0, help="шум записанной ориентации кадров, °")
    ap.add_argument("--resets", type=float, nargs="*", default=[], help="поворот по курсу после каждого «сброса ARCore», °")
    ap.add_argument("--hdr-lamps", type=float, default=None,
                    help="HDR-комната: лампы в 2^N раз ярче белого (для проверки этапов 2–3; истина — out/true_lights.json)")
    ap.add_argument("--auto-exposure", action="store_true", help="усиление кадров как у автоэкспозиции (медиана → 0,18)")
    ap.add_argument("--check", action="store_true", help="сразу собрать панораму и сравнить с исходной")
    args = ap.parse_args(argv)

    truth = None
    if args.hdr_lamps is not None:
        src, truth = procedural_hdr(args.width, args.hdr_lamps)
    elif args.source:
        src = cv2.imread(str(args.source), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255
        src = cv2.resize(src, (args.width, args.width // 2), interpolation=cv2.INTER_AREA)
    elif args.textured:
        src = textured_equirect(args.width)
    else:
        src = procedural_equirect(args.width)
    s = make_session(args.out, src, pos_jitter_m=args.pos_jitter, exposure_jitter_stops=args.exposure_jitter,
                     rot_noise_deg=args.rot_noise, reset_yaws=tuple(args.resets),
                     linear_source=args.hdr_lamps is not None, auto_exposure=args.auto_exposure, true_lights=truth)
    print(f"Синтетическая сессия: {len(s['frames'])} кадров → {args.out}")

    if args.check:
        from .panorama import main as panorama_main

        panorama_main([str(args.out), "--width", str(args.width)])
        from .panorama import build_panorama
        from .session import load_session

        pano = build_panorama(load_session(args.out).frames, args.width)
        result = compare(pano.rgb, pano.count, src)
        (args.out / "out" / "synthetic_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        diff = np.abs(pano.rgb - cv2.resize(src, (pano.W, pano.H), interpolation=cv2.INTER_AREA)).max(axis=2)
        cv2.imwrite(str(args.out / "out" / "synthetic_diff.png"), (np.clip(diff * 4, 0, 1) * 255).astype(np.uint8))
        print(f"Сравнение с исходной: {result}")


if __name__ == "__main__":
    main()
