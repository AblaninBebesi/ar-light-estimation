"""Этап 5: тип, цвет и интенсивность источников, фоновый свет → out/lights.json для рендера.

Интенсивность. Ядро лампы и даже ближний ореол на потолке пересвечены во всех кадрах (камера с автоэкспозицией
не может убавить экспозицию настолько), так что по самой лампе известна только нижняя граница. Поэтому силу
лампы берём по тому, как она освещает пол. Яркость пола в точке p (ламбертова поверхность):

    L(p) = ρ(p)/π · E_фон · (1 + Σₗ rₗ Gₗ(p)),     Gₗ(p) = cos θₗ / dₗ²,   rₗ = Iₗ / E_фон,

Gₗ известно из геометрии (пол — по hit-test, лампы — этап 4). В логарифмах альбедо ρ(p) — узор ковра — просто
аддитивный шум: log L = log(ρ E_фон/π) + log(1 + Σ rₗ Gₗ). Подбираем rₗ так, чтобы разброс «оставшегося альбедо»
log L − log(1 + Σ rₗ Gₗ) был минимальным (медиана абсолютных отклонений — устойчиво к предметам на полу).
Пиксели пола берём только рядом с точками, где hit-test нашёл именно пол (не кровать, не стол), и только по
крутым лучам (пологие упираются в стены). Итог Iₗ = rₗ · E_фон, где E_фон — освещённость пола от фона,
посчитанная по HDR-панораме без ламп. Так сила лампы выходит в тех же единицах, что и фон.

Фоновый свет: панорама, где ядра ламп заменены окружением (их свет даёт точечный источник), — env map для
отражений и сферические гармоники 3-го порядка (9 коэффициентов, как THREE.SphericalHarmonics3).
Цвет лампы — по непересвеченной части её ореола на потолке; цветовая температура — формула МакКами.

Запуск (из папки cv):  python -m pipeline.params ../data/sessions/<id>  → out/lights.json + картинки
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .detect import detect_lights
from .geometry import dirs_from_angles, equirect_angles, solid_angle_map
from .radiometry import auto_exposure, luminance

# ---------- сферические гармоники (базис и формулы — как в three.js) ----------

def sh_basis(d: np.ndarray) -> np.ndarray:
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([
        np.full_like(x, 0.282095), 0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y),
    ], axis=-1)


def sh_project(rgb: np.ndarray) -> np.ndarray:
    """Яркость панорамы (H×W×3) → 9×3 коэффициентов."""
    H, W = rgb.shape[:2]
    lam, phi = equirect_angles(W, H)
    B = sh_basis(dirs_from_angles(lam, phi)) * solid_angle_map(W, H)[..., None]
    return np.einsum("hwk,hwc->kc", B, rgb.astype(np.float64))


def sh_irradiance(sh: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Освещённость поверхности с нормалью n (…×3) от фона (как shGetIrradianceAt в three.js)."""
    x, y, z = n[..., 0:1], n[..., 1:2], n[..., 2:3]
    c = sh
    return (c[0] * 0.886227 + c[1] * 2 * 0.511664 * y + c[2] * 2 * 0.511664 * z + c[3] * 2 * 0.511664 * x
            + c[4] * 2 * 0.429043 * x * y + c[5] * 2 * 0.429043 * y * z + c[6] * (0.743125 * z * z - 0.247708)
            + c[7] * 2 * 0.429043 * x * z + c[8] * 0.429043 * (x * x - y * y))


def sh_radiance(sh: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.einsum("...k,kc->...c", sh_basis(d), sh)


# ---------- цвет ----------

def cct_mccamy(rgb_linear) -> float | None:
    """Цветовая температура (К) по линейному sRGB — формула МакКами по координатам xy."""
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    X, Y, Z = M @ np.asarray(rgb_linear, float)
    s = X + Y + Z
    if s <= 0:
        return None
    x, y = X / s, Y / s
    n = (x - 0.3320) / (0.1858 - y)
    return float(449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33)


def lamp_color(rgb: np.ndarray, region: np.ndarray, core: np.ndarray, clipped: np.ndarray) -> tuple[np.ndarray, int]:
    """Цвет лампы — средний цвет непересвеченной части её ореола (свет лампы на белом потолке)."""
    ring = region & ~core & ~clipped
    if ring.sum() < 20:
        ring = region & ~clipped
    if ring.sum() < 20:
        return np.ones(3), 0
    c = rgb[ring].astype(np.float64).mean(0)
    return c / max(c.max(), 1e-12), int(ring.sum())


# ---------- фон без ламп ----------

def remove_lights(rgb: np.ndarray, remove_mask: np.ndarray, out_w: int = 1024, grow_deg: float = 2.0) -> np.ndarray:
    """Панорама без источников, которые станут отдельным светом (ядра ламп, окна целиком):
    заливаем их окружением (inpaint в логарифмах, по каналам), чтобы их свет не учесть дважды."""
    small = cv2.resize(rgb, (out_w, out_w // 2), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(remove_mask.astype(np.uint8), (out_w, out_w // 2), interpolation=cv2.INTER_NEAREST)
    r = max(1, int(round(grow_deg / 360 * out_w)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if not mask.any():
        return small
    out = np.empty_like(small)
    for c in range(3):
        log = np.log(np.maximum(small[..., c], 1e-6)).astype(np.float32)
        out[..., c] = np.exp(cv2.inpaint(log, mask, 5, cv2.INPAINT_TELEA))
    return out


# ---------- сила лампы по освещению пола ----------

def floor_pixels(rgb: np.ndarray, usable: np.ndarray, center: np.ndarray, floor_y: float, floor_samples: np.ndarray,
                 k: float, max_lat_deg: float = -40.0, near_m: float = 0.4, work_w: int = 1024):
    """Пиксели панорамы, которые видят пол: крутые лучи (ниже max_lat_deg) и рядом (near_m) с точками,
    где hit-test нашёл пол. Возвращает (точки пола, яркость RGB)."""
    small = cv2.resize(rgb, (work_w, work_w // 2), interpolation=cv2.INTER_AREA)
    ok = cv2.resize(usable.astype(np.uint8), (work_w, work_w // 2), interpolation=cv2.INTER_NEAREST) > 0
    lam, phi = equirect_angles(work_w, work_w // 2)
    d = dirs_from_angles(lam, phi)
    lat = np.degrees(phi)
    sel = ok & (lat < max_lat_deg) & (lat > -80) & (luminance(small) > 0)
    dd = d[sel]
    t = (floor_y - center[1]) / dd[:, 1]
    p = center + t[:, None] * dd
    keep = t > 0
    p, L = p[keep], small[sel][keep].astype(np.float64)
    if len(floor_samples):
        near = np.zeros(len(p), bool)
        for chunk in range(0, len(p), 20000):
            q = p[chunk: chunk + 20000, [0, 2]]
            dist = np.min(np.linalg.norm(q[:, None, :] - floor_samples[None, :, [0, 2]], axis=2), axis=1)
            near[chunk: chunk + 20000] = dist < near_m * k
        p, L = p[near], L[near]
    return p, L


def geometry_terms(points: np.ndarray, lamp_positions: list[np.ndarray]) -> np.ndarray:
    """Gₗ(p) = cos θ / d² для горизонтального пола (нормаль вверх)."""
    G = []
    for P in lamp_positions:
        v = P - points
        dist = np.linalg.norm(v, axis=1)
        G.append(np.maximum(v[:, 1], 0) / dist**3)
    return np.stack(G, 1)


def fit_lamp_ratios(logL: np.ndarray, G: np.ndarray, steps: int = 81) -> dict:
    """rₗ = Iₗ / E_фон, при которых разброс «альбедо» log L − log(1 + G·r) минимален (медиана абс. отклонений).
    Поиск по сетке: rₗ·median(Gₗ) — доля прямого света в типичной точке — от 0,01 до 100."""
    def spread(r):
        res = logL - np.log1p(G @ r)
        return float(np.median(np.abs(res - np.median(res))))

    n = G.shape[1]
    scale = 1 / np.maximum(np.median(G, axis=0), 1e-12)
    grid = np.logspace(-2, 2, steps)
    r = np.zeros(n)
    base = spread(r)
    best = base
    curves = [None] * n
    for _ in range(3 if n > 1 else 1):  # покоординатный спуск по сетке
        for l in range(n):
            vals = []
            for g in grid:
                rr = r.copy()
                rr[l] = g * scale[l]
                vals.append(spread(rr))
            vals = np.array(vals)
            j = int(np.argmin(vals))
            if vals[j] < best or r[l] == 0:
                r[l], best = grid[j] * scale[l], vals[j]
            curves[l] = (grid * scale[l], vals)
    # интервал: где разброс не хуже минимума больше чем на 2 %
    intervals = []
    for l in range(n):
        xs, vals = curves[l]
        okk = vals <= best * 1.02
        intervals.append([float(xs[okk].min()), float(xs[okk].max())])
    return {"r": r, "spread": best, "spread_without_lamps": base, "improvement": 1 - best / base,
            "intervals": intervals, "curves": curves}


def arcore_ratio(session: dict) -> dict | None:
    """Оценка света самим ARCore (записана в каждом кадре при съёмке): освещённость от главного источника,
    делённая на фоновую освещённость (по нулевой гармонике: E ≈ 0,886·c₀₀, как в three.js). Обученная модель
    Google — используем как калибровку, когда пол не даёт надёжного ответа."""
    L = [f["light"] for f in session.get("frames", []) if f.get("light")]
    if len(L) < 10:
        return None
    w = np.array([0.2126, 0.7152, 0.0722])
    I = np.array([l["intensity"] for l in L]) @ w
    c00 = np.array([l["sh0"] for l in L]) @ w
    D = np.array([l["direction"] for l in L], float)
    ok = c00 > 1e-6
    ratio = I[ok] / (0.886227 * c00[ok])
    d = np.median(D, axis=0)
    return {"ratio": float(np.median(ratio)), "ratio_iqr": [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
            "frames": int(ok.sum()), "direction": (d / (np.linalg.norm(d) or 1)).tolist()}


# ---------- главное ----------

MIN_WINDOW_ELEVATION_DEG = 25.0  # направленный свет окна — не ниже этой высоты над горизонтом
WINDOW_MIN_LAT_DEG = -10.0  # часть области окна ниже этого — пол у двери, а не окно


def estimate_params(session_dir: Path, log=print) -> tuple[dict, dict]:
    out = session_dir / "out"
    rgb = np.load(out / "radiance.npy")
    clipped = cv2.imread(str(out / "clipped.png"), cv2.IMREAD_GRAYSCALE) > 0
    lb_file = out / "lower_bound.npy"
    lower = np.load(lb_file) if lb_file.exists() else None
    observed = rgb.sum(axis=2) > 0
    lights, info = detect_lights(rgb, clipped, observed=observed, lower_bound=lower)  # нужны маски ядер
    loc = json.loads((out / "lights_3d.json").read_text(encoding="utf-8"))
    session = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    k = loc["units_per_meter"]
    center = np.array(loc["center_xr"])
    floor_y = loc["floor_y_xr"]
    det_by_id = {l.id: l for l in lights}
    H, W = rgb.shape[:2]
    sa = solid_angle_map(W, H)

    lamps = [e for e in loc["lights"] if not e.get("duplicate_of") and e.get("position_xr") is not None]
    others = [e for e in loc["lights"] if not e.get("duplicate_of") and e.get("position_xr") is None]
    # Источники без 3D-положения (окна, далёкие) станут направленным светом. Слабые (< 5 % света таких
    # источников — блики, щели) пропускаем: их свет остаётся в фоне.
    dir_dets = [det_by_id[e["id"]] for e in others if e["id"] in det_by_id]
    dir_total = sum(d.irradiance for d in dir_dets) or 1.0
    dir_used = [d for d in dir_dets if d.irradiance / dir_total >= 0.05]

    # Окно как направленный свет: берём часть области не ниже WINDOW_MIN_LAT_DEG — ниже обычно освещённый
    # солнцем пол у двери, это не окно (он остаётся в фоне). Сила — освещённость площадки, обращённой к окну:
    # E = Σ L·max(0, cos ∠(d, d̄))·Δω (для большого источника края дают меньше, чем Σ L·Δω).
    lam_g, phi_g = equirect_angles(W, H)
    dirs_g = dirs_from_angles(lam_g, phi_g)
    lat_g = np.degrees(phi_g)
    window_info = {}
    for d in dir_used:
        wm = (info["_label"] == d.id) & (lat_g > WINDOW_MIN_LAT_DEG)
        if wm.sum() < 20:
            continue
        L = rgb[wm].astype(np.float64)
        w = luminance(L.astype(np.float32)) * sa[wm]
        c = (dirs_g[wm] * w[:, None]).sum(0)
        c /= np.linalg.norm(c)
        cos = np.maximum(dirs_g[wm] @ c, 0)
        E_cos = (L * (sa[wm] * cos)[:, None]).sum(0)
        from .detect import _shape
        _, size, _ = _shape(dirs_g[wm], w, sa[wm])
        window_info[d.id] = {"mask": wm, "direction": c, "E_rgb": E_cos, "size_deg": size,
                             "clipped_fraction": float(sa[wm & info["_clipped"]].sum() / sa[wm].sum())}

    # Фон без источников, которые станут отдельным светом: у ламп — ядро, у окон — их «оконная» часть
    # (иначе свет учтётся дважды: и в фоне, и как отдельный источник).
    remove = np.isin(info["_core_label"], [e["id"] for e in lamps])
    for wi in window_info.values():
        remove |= wi["mask"]
    env = remove_lights(rgb, remove)
    sh = sh_project(env)
    E_up = sh_irradiance(sh, np.array([0.0, 1.0, 0.0]))  # освещённость пола от фона (нормаль вверх)
    E_up_y = float(luminance(E_up.astype(np.float32)[None])[0])
    log(f"Сессия {session_dir.name}: освещённость пола от фона E_фон = {np.round(E_up, 4).tolist()} (R, G, B)")

    samples = np.array(session.get("floorSamples") or [], float).reshape(-1, 3)
    samples = samples[np.abs(samples[:, 1] - floor_y) < 0.1 * k] if len(samples) else samples
    pts, Lf = floor_pixels(rgb, observed & (info["_label"] == 0), center, floor_y, samples, k)
    fit = None
    if lamps and len(Lf) >= 300:
        G = geometry_terms(pts, [np.array(e["position_xr"]) for e in lamps])
        fit = fit_lamp_ratios(np.log(np.maximum(luminance(Lf.astype(np.float32)), 1e-9)), G)
        fit.update({"G": G, "L": Lf, "points": pts, "pixels": int(len(Lf))})
        log(f"  пол: {len(Lf)} пикселей рядом с {len(samples)} точками hit-test; разброс «альбедо» без ламп "
            f"{fit['spread_without_lamps']:.3f}, с лампами {fit['spread']:.3f} (лучше на {100 * fit['improvement']:.0f} %)")
    else:
        log(f"  пол: мало пикселей ({len(Lf)})")
    # подгонка по полу уверенная: заметно лучше «без ламп» и узкий интервал для каждой лампы
    floor_ok = fit is not None and fit["improvement"] >= 0.10 and all(
        iv[0] > 0 and iv[1] / iv[0] <= 3 for iv in fit["intervals"])
    ar = arcore_ratio(session)
    if ar:
        log(f"  ARCore: освещённость от главного света / фоновая = {ar['ratio']:.2f} (квартили {np.round(ar['ratio_iqr'], 2).tolist()}, "
            f"{ar['frames']} кадров), направление {np.round(ar['direction'], 2).tolist()}")
    if not floor_ok:
        log("  подгонка по полу неуверенная — сила ламп по калибровке ARCore" if ar else
            "  подгонка по полу неуверенная, оценки ARCore нет — сила ламп по нижней границе")
    # Главный свет ARCore — весь прямой свет с его стороны. Свет окон (и неба) мы меряем сами, поэтому лампам
    # достаётся только то, что окна не объясняют: окно в той же стороне вычитается полностью, сбоку — по косинусу.
    # Без этого на балконе (2026-11-28_18-31) весь свет неба по ARCore достался блику в стекле двери.
    E_lamps_arcore = None
    if ar:
        E_main = ar["ratio"] * E_up_y
        da = np.array(ar["direction"], float)
        E_win = sum(float(luminance(np.asarray(wi["E_rgb"], np.float32)[None])[0]) * max(0.0, float(np.dot(wi["direction"], da)))
                    for wi in window_info.values())
        E_lamps_arcore = E_main - E_win
        if window_info:
            log(f"  ARCore: главный свет {E_main:.3g}, из них окна в его стороне {E_win:.3g} → лампам {max(E_lamps_arcore, 0):.3g}")
        if E_lamps_arcore < 0.1 * E_main:
            log("  свет ARCore почти целиком объясняют окна — сила ламп по нижней границе")
            E_lamps_arcore = None
    # доли ламп в свете, приходящем в точку съёмки (по ореолам), — чтобы разделить оценку ARCore между лампами
    shares = np.array([det_by_id[e["id"]].irradiance if e["id"] in det_by_id else 0 for e in lamps], float)
    shares = shares / shares.sum() if shares.sum() > 0 else np.full(len(lamps), 1 / max(len(lamps), 1))

    result = []
    for i, e in enumerate(lamps):
        det = det_by_id.get(e["id"])
        P = np.array(e["position_xr"])
        dist = float(np.linalg.norm(P - center))
        region = info["_label"] == e["id"]
        core = info["_core_label"] == e["id"]
        color, ring_px = lamp_color(rgb, region, core, info["_clipped"])
        color_y = float(luminance(color.astype(np.float32)[None])[0])
        # нижняя граница: освещённость в точке съёмки от пересвеченного ядра × расстояние²
        E_core = (rgb[core] * sa[core][:, None]).sum(0) if core.any() else np.zeros(3)
        I_lb = float(luminance(E_core.astype(np.float32)[None])[0]) * dist**2
        I_arcore = shares[i] * E_lamps_arcore * dist**2 if E_lamps_arcore else None  # освещённость в точке съёмки × d²
        if floor_ok and fit["r"][i] > 0:
            I_y, method = float(fit["r"][i]) * E_up_y, "floor_fit"
        elif I_arcore is not None:
            I_y, method = I_arcore, "arcore_calibrated"
        else:
            I_y, method = I_lb, "lower_bound"
        if I_y < I_lb:
            I_y, method = I_lb, method + " → поднято до нижней границы"
        I_rgb = color / max(color_y, 1e-12) * I_y
        core_deg = max(det.core_size_deg) if det else 5.0
        entry = {
            "id": e["id"], "type": "point", "position_xr": e["position_xr"], "position_m": e["position_m"],
            "position_method": e["method"], "distance_m": round(dist / k, 3),
            "color": [round(float(x), 4) for x in color], "color_pixels": ring_px, "cct_k": round(cct_mccamy(color) or 0),
            "intensity_rgb": [float(f"{x:.5g}") for x in I_rgb], "intensity": float(f"{I_y:.5g}"),
            "intensity_method": method, "intensity_lower_bound": float(f"{I_lb:.5g}"),
            "intensity_over_lower_bound": round(I_y / max(I_lb, 1e-12), 2),
            "ratio_to_ambient": round(I_y / max(E_up_y, 1e-12), 4),  # Iₗ / E_фон, единицы ARCore²
            "ratio_interval": None if fit is None else [round(x / 1, 4) for x in fit["intervals"][i]],
            "intensity_arcore_calibrated": None if I_arcore is None else float(f"{I_arcore:.5g}"),
            "share_of_light": round(float(shares[i]), 3),
            # радиус для мягкой тени: угловой размер ядра на расстоянии лампы (с ограничением)
            "shadow_radius_xr": round(float(np.clip(np.tan(np.radians(core_deg / 2)) * dist, 0.02 * k, 0.3 * k)), 4),
        }
        result.append(entry)
        log(f"  #{e['id']}: точечный, {e['position_m']} м ({e['method']}), цвет {entry['color']} ≈ {entry['cct_k']} K "
            f"(по {ring_px} пикс. ореола), сила {I_y:.4g} — {method}, в {entry['intensity_over_lower_bound']}× выше нижней границы; "
            f"I/E_фон = {entry['ratio_to_ambient']:.3g}" + (f" (допустимо {entry['ratio_interval']})" if fit else ""))
    for e in others:
        det = det_by_id.get(e["id"])
        kind = "window" if det and any("окно" in f for f in det.flags) else "directional"
        if det is None or det.id not in window_info:
            result.append({"id": e["id"], "type": kind, "ignored": True,
                           "note": "слабый источник без положения (блик, щель) или без части выше горизонта — его свет оставлен в фоне"})
            continue
        wi = window_info[det.id]
        # Направленный свет: окно далеко и большое, его свет на предметы приходит почти параллельным пучком.
        d = np.array(wi["direction"], float)
        lat = float(np.degrees(np.arcsin(np.clip(d[1], -1, 1))))
        clamped = lat < MIN_WINDOW_ELEVATION_DEG
        if clamped:
            # Из точки съёмки середина окна может быть почти на горизонте, а для предметов на полу окно
            # (высотой ~2 м) видно выше. Поднимаем направление до MIN_WINDOW_ELEVATION_DEG, сохраняя азимут.
            h = np.array([d[0], 0.0, d[2]])
            h /= np.linalg.norm(h) or 1
            a = np.radians(MIN_WINDOW_ELEVATION_DEG)
            d = np.cos(a) * h + np.array([0.0, np.sin(a), 0.0])
        E_rgb = np.asarray(wi["E_rgb"], float)
        E_y = float(luminance(E_rgb.astype(np.float32)[None])[0])
        color = E_rgb / max(E_rgb.max(), 1e-12)
        size = wi["size_deg"]
        entry = {
            "id": det.id, "type": kind, "direction": [round(float(x), 5) for x in d],
            "direction_raw": [round(float(x), 5) for x in wi["direction"]], "elevation_raw_deg": round(lat, 1), "elevation_clamped": clamped,
            "color": [round(float(x), 4) for x in color], "cct_k": round(cct_mccamy(color) or 0),
            "intensity_rgb": [float(f"{x:.5g}") for x in E_rgb], "intensity": float(f"{E_y:.5g}"),
            "intensity_method": "irradiance_at_capture_point" + (" (частично пересвечено — нижняя граница)" if wi["clipped_fraction"] > 0.3 else ""),
            "ratio_to_ambient": round(E_y / max(E_up_y, 1e-12), 4),
            "share_of_window_light": round(det.irradiance / dir_total, 3),
            "size_deg": [round(float(x), 1) for x in size],
            # мягкость тени: тангенс половины углового размера окна — «радиус» источника на единицу расстояния
            "shadow_softness": round(float(np.tan(np.radians(min(max(size), 90) / 2))), 3),
        }
        result.append(entry)
        log(f"  #{det.id}: {'окно' if kind == 'window' else 'направленный'} — направленный свет, высота {lat:+.0f}°"
            f"{f' → {MIN_WINDOW_ELEVATION_DEG:.0f}°' if clamped else ''}, размер {size[0]:.0f}°×{size[1]:.0f}°, "
            f"цвет ≈ {entry['cct_k']} K, освещённость {E_y:.4g} (E/E_фон = {entry['ratio_to_ambient']:.3g})")

    cv2.imwrite(str(out / "env_no_lights.hdr"), env[:, :, ::-1].astype(np.float32))
    data = {
        "session": session_dir.name,
        "space": "система мира съёмки: local-floor сессии захвата, повороты уточнены (этап 1); y вверх",
        "units": "длины — единицы ARCore (1 м = units_per_meter); яркость — единицы HDR-панорамы (среднее усиление кадров = 1)",
        "units_per_meter": k, "floor_y_xr": floor_y, "center_xr": loc["center_xr"],
        "lights": result,
        "ambient": {"sh9_rgb": np.round(sh, 6).tolist(), "irradiance_up_rgb": np.round(E_up, 6).tolist(),
                    "env_map": "env_no_lights.hdr", "env_map_full": "radiance.hdr"},
        "floor_fit": None if fit is None else {"pixels": fit["pixels"], "floor_samples": int(len(samples)),
                                               "spread": round(fit["spread"], 4), "spread_without_lamps": round(fit["spread_without_lamps"], 4),
                                               "improvement": round(fit["improvement"], 4), "confident": bool(floor_ok)},
        "arcore": ar,
        "display_exposure": auto_exposure(rgb, observed),
    }
    extras = {"rgb": rgb, "env": env, "sh": sh, "fit": fit, "info": info, "lights_det": lights, "observed": observed,
              "center": center, "floor_y": floor_y, "k": k, "E_up_y": E_up_y}
    return data, extras


def main(argv=None):
    from . import viz

    ap = argparse.ArgumentParser(description="Этап 5: тип, цвет, интенсивность источников и фоновый свет")
    ap.add_argument("session", type=Path)
    args = ap.parse_args(argv)
    data, ex = estimate_params(args.session)
    out = args.session / "out"
    viz.save_params_overview(out / "params_overview.jpg", data, ex)
    viz.save_floor_fit(out / "floor_fit.png", data, ex)
    viz.save_ambient(out / "ambient.png", data, ex)
    viz.save_spheres_preview(out / "spheres_preview.png", data, ex)

    truth_file, scene_file = out / "true_lights_3d.json", out / "true_scene.json"
    if truth_file.exists() and scene_file.exists() and ex["fit"] is not None:
        T = json.loads(truth_file.read_text(encoding="utf-8"))
        S = json.loads(scene_file.read_text(encoding="utf-8"))
        lamps = [l for l in data["lights"] if l.get("position_xr")]
        rows = []
        for t in T:
            tp = np.array(t["position"])
            i = min(range(len(lamps)), key=lambda j: np.linalg.norm(np.array(lamps[j]["position_xr"]) - tp))
            rows.append({"truth": t["name"], "found_id": lamps[i]["id"],
                         "true_I_over_floor_ambient": round(t["intensity"] / S["ambient_irradiance"], 3),
                         "estimated_r": round(float(ex["fit"]["r"][i]), 3)})
        data["vs_truth"] = rows
        print("  сравнение с истиной (Iₗ / освещённость пола от фона):", rows)
    (out / "lights.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out / 'lights.json'}")


if __name__ == "__main__":
    main()
