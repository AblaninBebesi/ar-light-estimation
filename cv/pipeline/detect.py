"""Этап 3: поиск источников света на HDR-панораме (out/radiance.npy, out/clipped.png).

Что выяснили на реальных съёмках: камера не может убавить экспозицию настолько, чтобы ядро лампы
перестало пересвечиваться. Поэтому лампа на панораме — пересвеченное «ядро» (известна только нижняя
граница яркости, ~3,5–4,5 ступени выше медианы сцены) внутри яркого ореола: плафон и освещённый потолок.

1. Яркость Y в ступенях относительно медианы сцены: s = log₂(Y / median).
2. Затравки: s > seed_stops (3,5 ступени ≈ ×11 к медиане) или пересвеченные места с нижней границей
   выше clipped_min_stops (3 ступени). Пересвеченное пятно с границей +2 ступени — просто белый предмет,
   который камера пересветила, а не лампа.
3. Источник — связная область s > region_stops (2,5 ступени), содержащая затравку: ядра и ореол одной
   лампы — один источник. Внутри — «ядро»: связная часть ярче (пик − 1 ступень) вокруг пика; его
   направление пригодится, если моделировать лампу точечным источником.
4. Связность — с учётом шва панорамы (левый и правый края — соседи). Площади — в телесном угле.
5. Признаки: направление (центр масс на сфере с весом Y·Δω), телесный угол, угловые размеры и
   вытянутость (PCA в касательной плоскости), освещённость в точке съёмки E = Σ L·Δω, цвет, доля пересвета.
6. Пометки: ниже горизонта без пересвета — возможное отражение; большой у горизонта — возможное окно.

Запуск (из папки cv):  python -m pipeline.detect ../data/sessions/<id>  → out/lights_detected.json + картинки
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import dirs_from_angles, equirect_angles, solid_angle_map
from .radiometry import luminance


# ---------- связность на сфере ----------

def label_wrap(mask: np.ndarray) -> tuple[int, np.ndarray]:
    """Связные компоненты (8-связность) с учётом шва: столбцы 0 и W−1 — соседи."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    left, right = lab[:, 0], lab[:, -1]
    H = mask.shape[0]
    for y in range(H):
        for dy in (-1, 0, 1):
            yy = y + dy
            if 0 <= yy < H and left[y] and right[yy]:
                ra, rb = find(left[y]), find(right[yy])
                if ra != rb:
                    parent[rb] = ra
    roots = {}
    remap = np.zeros(n, np.int32)
    for k in range(1, n):
        r = find(k)
        roots.setdefault(r, len(roots) + 1)
        remap[k] = roots[r]
    return len(roots), remap[lab]


# ---------- источники ----------

@dataclass
class Light:
    id: int
    direction: list[float]  # центр области: единичный вектор в системе мира (local-floor, y вверх)
    lat_deg: float  # высота над горизонтом
    lon_deg: float
    solid_angle_sr: float
    size_deg: list[float]  # угловые размеры области по главным осям (≈ полная ширина)
    elongation: float  # отношение осей (1 — круглый)
    peak_stops: float  # пик яркости, ступени над медианой сцены (для пересвета — нижняя граница)
    core_direction: list[float]  # направление на самое яркое ядро
    core_solid_angle_sr: float
    core_size_deg: list[float]
    irradiance_rgb: list[float]  # E = Σ L·Δω по области, линейные единицы панорамы
    irradiance: float  # то же, яркость (Y)
    color: list[float]  # цвет (RGB, нормирован на максимум 1)
    clipped_fraction: float  # доля области (по телесному углу), где известна только нижняя граница
    cores: int  # сколько затравок вошло в область
    zone: str  # выше горизонта / у горизонта / ниже горизонта
    flags: list[str] = field(default_factory=list)
    pixel_count: int = 0


def _tangent_basis(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 1.0, 0.0]) if abs(c[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, c)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(c, e1)


def _shape(dirs: np.ndarray, weights: np.ndarray, sa: np.ndarray):
    """Центр (с весом weights) и угловые размеры области по главным осям (PCA с весом телесного угла)."""
    c = (dirs * weights[:, None]).sum(0)
    c /= np.linalg.norm(c)
    e1, e2 = _tangent_basis(c)
    uv = np.stack([dirs @ e1, dirs @ e2], 1)
    cov = np.cov(uv.T, aweights=sa) if len(dirs) > 2 else np.eye(2) * 1e-8
    ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-12))[::-1]
    size = [float(np.degrees(4 * np.sqrt(x))) for x in ev]  # для равномерного диска ширина = 4σ
    return c, size, float(np.sqrt(ev[0] / ev[1]))


def detect_lights(rgb: np.ndarray, clipped: np.ndarray, seed_stops: float = 3.5, region_stops: float = 2.5,
                  clipped_min_stops: float = 3.0, core_drop_stops: float = 1.0, min_solid_angle: float = 3e-5,
                  merge_deg: float = 3.0, observed: np.ndarray | None = None,
                  lower_bound: np.ndarray | None = None) -> tuple[list[Light], dict]:
    """merge_deg — пятна ближе этого угла считаются одним источником: если камера смещалась во время съёмки,
    близкая лампа из-за параллакса оставляет на панораме несколько «призраков» в паре градусов друг от друга.
    lower_bound — карта наибольшей нижней границы яркости по кадрам (этап 2): лампа, пересвеченная хотя бы
    в одном кадре с высокой границей, становится затравкой, даже если слияние её «смыло»."""
    H, W = rgb.shape[:2]
    Y = luminance(rgb)
    if observed is None:
        observed = Y > 0
    med = float(np.median(Y[observed & (Y > 0)]))
    if lower_bound is not None:
        lb = np.nan_to_num(lower_bound.astype(np.float32))
        from_lb = lb > Y
        Y = np.maximum(Y, lb)
        rgb = np.where(from_lb[..., None], rgb * (Y / np.maximum(luminance(rgb), 1e-9))[..., None], rgb)
        rgb = np.where((from_lb & (luminance(rgb) <= 0))[..., None], Y[..., None], rgb)
        clipped = clipped | (from_lb & (lb > 0))
    s = np.log2(np.maximum(Y, med * 2.0**-10) / med)
    s[~observed] = -10
    lam, phi = equirect_angles(W, H)
    dirs = dirs_from_angles(lam, phi)
    sa = solid_angle_map(W, H)

    seeds = observed & ((s > seed_stops) | (clipped & (s > clipped_min_stops)))
    n_seed, seed_lab = label_wrap(seeds)
    region = observed & ((s > region_stops) | seeds)
    r_px = max(1, int(round(merge_deg / 360 * W)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    n_reg, reg_lab = label_wrap(cv2.dilate(region.astype(np.uint8), kernel) > 0)
    with_seed = np.unique(reg_lab[seeds])
    with_seed = with_seed[with_seed > 0]

    lights: list[Light] = []
    masks: list[np.ndarray] = []
    core_masks: list[np.ndarray] = []
    for comp in with_seed:
        m = (reg_lab == comp) & region
        omega = float(sa[m].sum())
        if omega < min_solid_angle:
            continue
        L = rgb[m].astype(np.float64)
        c, size, elong = _shape(dirs[m], luminance(L.astype(np.float32)) * sa[m], sa[m])

        # ядро: если пик пересвечен — пересвеченное пятно вокруг него (сама лампочка);
        # иначе — связная часть вокруг пика, не тусклее (пик − core_drop_stops)
        peak = float(s[m].max())
        ipk = np.unravel_index(np.argmax(np.where(m, s, -np.inf)), s.shape)
        core = np.zeros_like(m)
        if clipped[ipk]:
            # маска пересвета бывает «дырявой» — смыкаем мелкие разрывы
            closed = cv2.morphologyEx(clipped.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            _, core_lab = label_wrap(m & (closed | clipped))
            # У лампочки под плафоном пересвечены и она сама, и блик на плафоне, а «пик» у обоих — одна и та же
            # нижняя граница; argmax брал первое пятно по строкам — блик над лампой (сессия 18-09, сдвиг ~5°).
            # Берём самое крупное пересвеченное пятно среди тех, чей пик не ниже общего более чем на 0,25 ступени.
            best, best_area = core_lab[ipk], -1.0
            for cid in np.unique(core_lab[m & (core_lab > 0)]):
                cm = core_lab == cid
                if s[cm].max() >= peak - 0.25 and sa[cm].sum() > best_area:
                    best, best_area = cid, float(sa[cm].sum())
            core = core_lab == best
        if core.sum() < 10:
            _, core_lab = label_wrap(m & (s > peak - core_drop_stops))
            core = core_lab == core_lab[ipk]
        cc, csize, _ = _shape(dirs[core], luminance(rgb[core]) * sa[core], sa[core])

        E = (L * sa[m][:, None]).sum(0)
        Ey = float(luminance(E.astype(np.float32)[None])[0])
        lat = float(np.degrees(np.arcsin(np.clip(c[1], -1, 1))))
        lon = float(np.degrees(np.arctan2(c[0], -c[2])))
        clip_frac = float(sa[m & clipped].sum() / omega)
        zone = "выше горизонта" if lat > 20 else "ниже горизонта" if lat < -20 else "у горизонта"
        flags = []
        if lat < -15 and clip_frac == 0:
            flags.append("возможное отражение (ниже горизонта, без пересвета)")
        if omega > 0.05 and abs(lat) < 35:
            flags.append("возможное окно (большой, у горизонта)")
        lights.append(Light(
            id=0, direction=[round(float(x), 5) for x in c], lat_deg=round(lat, 2), lon_deg=round(lon, 2),
            solid_angle_sr=round(omega, 6), size_deg=[round(x, 2) for x in size], elongation=round(elong, 2),
            peak_stops=round(peak, 2), core_direction=[round(float(x), 5) for x in cc],
            core_solid_angle_sr=round(float(sa[core].sum()), 6), core_size_deg=[round(x, 2) for x in csize],
            irradiance_rgb=[float(f"{x:.5g}") for x in E], irradiance=float(f"{Ey:.5g}"),
            color=[round(float(x), 3) for x in E / E.max()], clipped_fraction=round(clip_frac, 3),
            cores=int(len(np.unique(seed_lab[m & seeds]))), zone=zone, flags=flags, pixel_count=int(m.sum()),
        ))
        masks.append(m)
        core_masks.append(core)

    order = sorted(range(len(lights)), key=lambda i: -lights[i].irradiance)
    label = np.zeros((H, W), np.int32)
    core_label = np.zeros((H, W), np.int32)
    for new_id, i in enumerate(order, 1):
        lights[i].id = new_id
        label[masks[i]] = new_id
        core_label[core_masks[i]] = new_id
    lights = [lights[i] for i in order]
    info = {"median_luminance": med, "seed_stops": seed_stops, "region_stops": region_stops,
            "clipped_min_stops": clipped_min_stops, "seed_blobs": n_seed, "lights": len(lights),
            "_stops": s, "_label": label, "_core_label": core_label, "_clipped": clipped}  # «_» — только в памяти
    return lights, info


def evaluate(lights: list[Light], truth: list[dict], max_angle_deg: float = 5.0) -> dict:
    """Для синтетики: сопоставить найденные источники с истинными по углу (направление ядра)."""
    found = []
    used = set()
    for t in truth:
        tv = np.array(t["direction"])
        best = None
        for l in lights:
            if l.id in used:
                continue
            ang = float(np.degrees(np.arccos(np.clip(np.dot(tv, l.core_direction), -1, 1))))
            if ang < max_angle_deg and (best is None or ang < best[1]):
                best = (l.id, ang)
        if best:
            used.add(best[0])
        found.append({"truth": t["name"], "found_id": best[0] if best else None,
                      "angle_error_deg": round(best[1], 3) if best else None})
    return {
        "recall": round(sum(f["found_id"] is not None for f in found) / max(1, len(truth)), 3),
        "precision": round(len(used) / max(1, len(lights)), 3),
        "matches": found,
    }


def main(argv=None):
    from . import viz

    ap = argparse.ArgumentParser(description="Этап 3: поиск источников света на HDR-панораме")
    ap.add_argument("session", type=Path)
    ap.add_argument("--seed-stops", type=float, default=3.5, help="порог затравки, ступени над медианой")
    ap.add_argument("--region-stops", type=float, default=2.5, help="граница области источника, ступени над медианой")
    ap.add_argument("--clipped-min-stops", type=float, default=3.0, help="пересвет считается затравкой, если его нижняя граница выше")
    args = ap.parse_args(argv)

    out = args.session / "out"
    rgb = np.load(out / "radiance.npy")
    clipped = cv2.imread(str(out / "clipped.png"), cv2.IMREAD_GRAYSCALE) > 0
    observed = rgb.sum(axis=2) > 0
    lb_file = out / "lower_bound.npy"
    lower = np.load(lb_file) if lb_file.exists() else None
    lights, info = detect_lights(rgb, clipped, args.seed_stops, args.region_stops, args.clipped_min_stops,
                                 observed=observed, lower_bound=lower)
    total = sum(x.irradiance for x in lights) or 1
    print(f"Сессия {args.session.name}: затравок {info['seed_blobs']}, источников {len(lights)}")
    for l in lights:
        print(f"  #{l.id}: {l.zone}, высота {l.lat_deg:+.1f}°, азимут {l.lon_deg:+.1f}°, размер {l.size_deg[0]:.1f}°×{l.size_deg[1]:.1f}° "
              f"(ядро {l.core_size_deg[0]:.1f}°×{l.core_size_deg[1]:.1f}°), Ω = {l.solid_angle_sr:.2e} ср, пик +{l.peak_stops:.1f} ступ., "
              f"пересвет {100 * l.clipped_fraction:.0f}%, ядер {l.cores}, доля освещённости {l.irradiance / total:.0%}"
              + (f" — {'; '.join(l.flags)}" if l.flags else ""))

    viz.save_detection(out / "detect_overlay.jpg", rgb, observed, info, lights)
    viz.save_detection_histogram(out / "detect_histogram.png", info, observed)
    viz.save_light_crops(out / "detect_crops.jpg", rgb, observed, info, lights)

    result = {"session": args.session.name, **{k: v for k, v in info.items() if not k.startswith("_")},
              "lights": [asdict(l) for l in lights]}
    truth_file = out / "true_lights.json"
    if truth_file.exists():
        result["vs_truth"] = evaluate(lights, json.loads(truth_file.read_text(encoding="utf-8")))
        print(f"  сравнение с истиной: {result['vs_truth']}")
    (out / "lights_detected.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out / 'lights_detected.json'}")


if __name__ == "__main__":
    main()
