"""Этап 1: сборка панорамы из кадров с известными позами камеры.

Обратное отображение: для каждого пикселя панорамы берём его направление d, проецируем в каждый кадр
и, если точка попала в кадр, берём значение с весом (выше в центре кадра). Позицию камеры не учитываем:
все направления считаем бесконечно удалёнными (ошибку параллакса показывает trajectory.png).
На этом этапе яркость кадров не выравнивается — это этап 2.

Запуск (из папки cv):  python -m pipeline.panorama ../data/sessions/<id> [--width 2048]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import equirect_dirs, project_dirs
from .session import Frame, load_session, select_frames, split_segments


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Билинейная выборка img (H×W×C) в точках с индексными координатами (x, y)."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(np.int32), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int32), 0, h - 2)
    ax = (x - x0)[:, None].astype(np.float32)
    ay = (y - y0)[:, None].astype(np.float32)
    return (
        img[y0, x0] * (1 - ax) * (1 - ay)
        + img[y0, x0 + 1] * ax * (1 - ay)
        + img[y0 + 1, x0] * (1 - ax) * ay
        + img[y0 + 1, x0 + 1] * ax * ay
    )


@dataclass
class FrameSamples:
    frame: Frame
    idx: np.ndarray  # плоские индексы пикселей панорамы, которые видит кадр
    rgb: np.ndarray  # N×3, значения кадра в этих направлениях
    weight: np.ndarray  # N, вес (1 в центре кадра → 0 у края)


def iter_frame_samples(frames: list[Frame], W: int, feather_power: float = 1.0):
    """Для каждого кадра — какие пиксели панорамы он покрывает и какими значениями."""
    H = W // 2
    dirs = equirect_dirs(W, H).reshape(-1, 3)
    for f in frames:
        K = f.K
        img = f.load_rgb()
        if img.shape[:2] != (K.H, K.W):
            raise ValueError(f"кадр {f.n}: размер {img.shape[1]}×{img.shape[0]}, а в session.json {K.W}×{K.H}")
        # грубый отбор по углу к оптической оси, чтобы не проецировать всю сферу
        half_diag = np.arctan(np.hypot(K.W / 2 / K.fx, K.H / 2 / K.fy))
        cos_lim = np.cos(min(half_diag + np.radians(2), np.pi / 2 - 1e-3))
        cand = np.nonzero(dirs @ f.forward.astype(np.float32) > cos_lim)[0]
        u, v, valid = project_dirs(dirs[cand].astype(np.float64), f.R, K)
        x, y = u - 0.5, v - 0.5  # непрерывные координаты → индексные (центр пикселя j — в u = j + 0.5)
        inside = valid & (x >= 0) & (x <= K.W - 1) & (y >= 0) & (y <= K.H - 1)
        x, y = x[inside], y[inside]
        wu = 1 - np.abs(2 * x / (K.W - 1) - 1)
        wv = 1 - np.abs(2 * y / (K.H - 1) - 1)
        weight = (wu * wv) ** feather_power + 1e-4
        yield FrameSamples(f, cand[inside], bilinear(img, x, y), weight.astype(np.float32))


@dataclass
class Panorama:
    rgb: np.ndarray  # H×W×3, float32, sRGB [0, 1]
    weight: np.ndarray  # H×W, сумма весов
    count: np.ndarray  # H×W, сколько кадров видели пиксель

    @property
    def W(self) -> int:
        return self.rgb.shape[1]

    @property
    def H(self) -> int:
        return self.rgb.shape[0]


def build_panorama(frames: list[Frame], W: int = 2048, verbose: bool = False) -> Panorama:
    H = W // 2
    acc = np.zeros((H * W, 3), np.float32)
    wsum = np.zeros(H * W, np.float32)
    cnt = np.zeros(H * W, np.int32)
    for k, s in enumerate(iter_frame_samples(frames, W), 1):
        acc[s.idx] += s.rgb * s.weight[:, None]
        wsum[s.idx] += s.weight
        cnt[s.idx] += 1
        if verbose and k % 25 == 0:
            print(f"  {k}/{len(frames)} кадров")
    rgb = np.where(wsum[:, None] > 0, acc / np.maximum(wsum, 1e-8)[:, None], 0)
    return Panorama(rgb.reshape(H, W, 3), wsum.reshape(H, W), cnt.reshape(H, W))


def coverage_stats(count: np.ndarray) -> dict:
    """Доли покрытой сферы по телесному углу: всего, потолок (φ > 40°), стены, пол (φ < −40°)."""
    from .geometry import equirect_angles, solid_angle_map

    H, W = count.shape
    sa = solid_angle_map(W, H)
    _, phi = equirect_angles(W, H)
    lat = np.degrees(phi)
    covered = count > 0
    zones = {"all": np.ones_like(covered), "ceiling": lat > 40, "middle": (lat >= -40) & (lat <= 40), "floor": lat < -40}
    return {k: round(float(100 * sa[z & covered].sum() / sa[z].sum()), 1) for k, z in zones.items()}


def main(argv=None):
    from . import viz

    ap = argparse.ArgumentParser(description="Сборка панорамы из сессии захвата (этап 1)")
    ap.add_argument("session", type=Path, help="папка data/sessions/<id>")
    ap.add_argument("--width", type=int, default=2048, help="ширина панорамы (высота — вдвое меньше)")
    ap.add_argument("--max-speed", type=float, default=25.0, help="отбрасывать кадры при повороте быстрее, °/с")
    ap.add_argument("--arcore", action="store_true", help="взять позы ARCore, даже если есть уточнённые (pipeline.refine)")
    args = ap.parse_args(argv)

    t0 = time.time()
    session = load_session(args.session, refined=not args.arcore)
    kept, rejected = select_frames(session.frames, max_speed_deg=args.max_speed)
    if session.data.get("_refined"):
        # у остальных кадров ориентация ARCore — она в другой системе, не смешиваем
        kept = [f for f in kept if f.refined]
    source = "уточнённые повороты (pipeline.refine)" if session.data.get("_refined") else "позы ARCore"
    print(f"Сессия {session.id}: кадров {len(session.frames)}, оставлено {len(kept)}, отброшено {len(rejected)}; {source}")
    if session.missing:
        print(f"  нет файлов для кадров: {session.missing[:10]}{'…' if len(session.missing) > 10 else ''}")
    for f, why in rejected[:10]:
        print(f"  кадр {f.n}: {why}")
    if not kept:
        raise SystemExit("нет кадров для панорамы")

    pano = build_panorama(kept, args.width, verbose=True)
    out = session.out_dir
    suffix = "_arcore" if args.arcore else ""
    viz.save_rgb(out / f"panorama{suffix}.jpg", pano.rgb)
    viz.save_coverage(out / "coverage.png", pano.count)
    viz.save_footprints(out / f"footprints{suffix}.jpg", pano.rgb, kept)
    traj = viz.save_trajectory(out / "trajectory.png", kept, session.units_per_meter, split_segments(kept))

    stats = {
        "session": session.id,
        "rotations": source,
        "width": pano.W,
        "height": pano.H,
        "frames_total": len(session.frames),
        "frames_used": len(kept),
        "frames_rejected": [{"n": f.n, "reason": why} for f, why in rejected],
        "frames_missing": session.missing,
        "coverage_percent": coverage_stats(pano.count),
        "median_frames_per_pixel": float(np.median(pano.count[pano.count > 0])) if (pano.count > 0).any() else 0,
        **traj,
        "seconds": round(time.time() - t0, 1),
    }
    (out / f"panorama{suffix}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово за {stats['seconds']} с → {out}")
    print(f"  покрытие: {stats['coverage_percent']}")
    print(f"  смещение камеры от центра: до {traj['max_offset_cm']} см, ошибка направления для объекта в 2 м — до {traj['max_parallax_deg_at_2m']}°")


if __name__ == "__main__":
    main()
