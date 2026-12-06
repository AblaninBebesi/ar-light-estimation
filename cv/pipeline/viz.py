"""Картинки «под капотом» для отчёта: панорама, покрытие, контуры кадров, траектория камеры."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .geometry import dirs_to_equirect, unproject_pixels  # noqa: E402
from .session import Frame  # noqa: E402


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_rgb(path: Path, rgb: np.ndarray, quality: int = 92) -> None:
    cv2.imwrite(str(path), to_uint8(rgb)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])


def _lat_lines(ax, W: int, H: int) -> None:
    for lat, label in [(40, "40°"), (0, "горизонт"), (-40, "−40°")]:
        y = (90 - lat) / 180 * H
        ax.axhline(y, color="white", lw=0.6, alpha=0.6)
        ax.text(4, y - 4, label, color="white", fontsize=7)


def save_coverage(path: Path, count: np.ndarray) -> None:
    H, W = count.shape
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=120)
    im = ax.imshow(count, cmap="viridis", vmin=0, vmax=max(4, int(np.percentile(count, 99))))
    _lat_lines(ax, W, H)
    ax.set_title("Покрытие: сколько кадров видели каждое направление")
    ax.set_xlabel("долгота →")
    ax.set_ylabel("широта (верх — потолок)")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.025, label="кадров")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def frame_outline_dirs(f: Frame, n: int = 16) -> np.ndarray:
    """Направления точек по контуру кадра (по часовой стрелке)."""
    W, H = f.K.W, f.K.H
    t = np.linspace(0, 1, n, endpoint=False)
    u = np.concatenate([t * W, np.full(n, W), (1 - t) * W, np.zeros(n)])
    v = np.concatenate([np.zeros(n), t * H, np.full(n, H), (1 - t) * H])
    return unproject_pixels(u, v, f.R, f.K)


def save_footprints(path: Path, pano_rgb: np.ndarray, frames: list[Frame]) -> None:
    """Контуры кадров поверх панорамы; цвет — порядок съёмки (синий → жёлтый)."""
    H, W = pano_rgb.shape[:2]
    img = to_uint8(pano_rgb * 0.75)[:, :, ::-1].copy()
    cmap = plt.get_cmap("plasma")
    for k, f in enumerate(frames):
        x, y = dirs_to_equirect(frame_outline_dirs(f), W, H)
        pts = np.stack([x, y], axis=1)
        pts = np.vstack([pts, pts[:1]])
        color = tuple(int(255 * c) for c in cmap(k / max(1, len(frames) - 1))[2::-1])
        # разрываем линию там, где она переходит через шов панорамы
        start = 0
        for i in range(1, len(pts)):
            if abs(pts[i, 0] - pts[i - 1, 0]) > W / 2:
                cv2.polylines(img, [np.round(pts[start:i]).astype(np.int32)], False, color, 1, cv2.LINE_AA)
                start = i
        cv2.polylines(img, [np.round(pts[start:]).astype(np.int32)], False, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_trajectory(path: Path, frames: list[Frame], units_per_meter: float, segments: np.ndarray | None = None) -> dict:
    """Где была камера во время съёмки (вид сверху) и чем это грозит: ошибка направления из-за параллакса.
    Если ARCore сбрасывал карту (segments), позиции сравниваем внутри каждого сегмента."""
    pos = np.array([f.position for f in frames]) / units_per_meter  # реальные метры
    if segments is None:
        segments = np.zeros(len(frames), int)
    center = pos.mean(axis=0)
    off = pos.copy()
    for s in np.unique(segments):
        off[segments == s] -= pos[segments == s].mean(axis=0)
    dist_cm = 100 * np.linalg.norm(off, axis=1)
    t = np.array([f.t for f in frames]) / 1000
    parallax_2m = np.degrees(np.arctan(dist_cm / 100 / 2.0))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=120)
    sc = a1.scatter(100 * off[:, 0], 100 * off[:, 2], c=t, cmap="viridis", s=12)
    a1.plot(100 * off[:, 0], 100 * off[:, 2], color="gray", lw=0.5, alpha=0.6)
    a1.add_patch(plt.Circle((0, 0), 15, fill=False, ls="--", color="tab:red"))
    a1.set_aspect("equal")
    a1.set_title("Камера, вид сверху (см от центра)" + (f"; сегментов: {segments.max() + 1}" if segments.max() > 0 else ""))
    a1.set_xlabel("x, см")
    a1.set_ylabel("z, см")
    fig.colorbar(sc, ax=a1, fraction=0.04, label="время, с")
    a2.plot(t, dist_cm, label="смещение от центра, см")
    a2.plot(t, parallax_2m * 10, label="ошибка направления для объекта в 2 м, ×0.1°")
    a2.axhline(15, ls="--", color="tab:red", lw=0.8)
    a2.set_xlabel("время, с")
    a2.legend(fontsize=8)
    a2.set_title("Параллакс: насколько панорама «не из одной точки»")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {
        "center_xyz_m": [round(float(c), 3) for c in center],
        "segments": int(segments.max() + 1),
        "max_offset_cm": round(float(dist_cm.max()), 1),
        "median_offset_cm": round(float(np.median(dist_cm)), 1),
        "max_parallax_deg_at_2m": round(float(parallax_2m.max()), 1),
    }


# ---------- этап 2: яркость ----------

def save_gains(path: Path, frames: list[Frame], log2_gain: np.ndarray) -> None:
    """Усиление камеры по кадрам: как автоэкспозиция и баланс белого менялись во время съёмки."""
    n = np.array([f.n for f in frames])
    pitch = np.degrees(np.arcsin(np.clip([f.forward[1] for f in frames], -1, 1)))
    lum = log2_gain @ np.array([0.2126, 0.7152, 0.0722])
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=120)
    for c, color in enumerate(["tab:red", "tab:green", "tab:blue"]):
        ax.plot(n, log2_gain[:, c], ".", ms=2.5, color=color, alpha=0.5)
    ax.plot(n, lum, "-", color="black", lw=1, label="усиление (яркость), ступени")
    ax.set_xlabel("номер кадра")
    ax.set_ylabel("log₂ усиления, ступени")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(n, pitch, color="gray", lw=0.8, alpha=0.6, label="наклон камеры, °")
    ax2.set_ylabel("наклон камеры, ° (вверх +)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
    ax.set_title("Автоэкспозиция камеры по кадрам (точки — каналы R, G, B: виден и дрейф баланса белого)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_luminance_map(path: Path, rad) -> None:
    """Яркость панорамы в ступенях относительно медианы (лог. шкала); голубой контур — пересвечено (нижняя граница)."""
    from .radiometry import luminance

    Y = luminance(rad.rgb)
    med = np.median(Y[rad.observed & (Y > 0)])
    # совсем чёрные пиксели (ниже шума камеры) рисуем самым тёмным цветом, белым — только неснятое
    stops = np.log2(np.maximum(Y, med * 2.0**-8) / med)
    stops[~rad.observed] = np.nan
    H, W = Y.shape
    fig, ax = plt.subplots(figsize=(11, 6), dpi=120)
    im = ax.imshow(stops, cmap="turbo", vmin=-5, vmax=max(6, float(np.nanpercentile(stops, 99.95))))
    if rad.clipped.any():
        ax.contour(rad.clipped.astype(float), levels=[0.5], colors="cyan", linewidths=0.8)
    _lat_lines(ax, W, H)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Яркость сцены, ступени относительно медианы (голубой контур — пересвечено, известна только нижняя граница)")
    fig.colorbar(im, ax=ax, fraction=0.025, label="ступени (×2 на ступень)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_bright_exposures(path: Path, rad, exposure: float, evs=(0, -2, -4, -6)) -> None:
    """Самая яркая область панорамы при разных экспозициях: если в ней видна структура при −4…−6 EV,
    значит, слияние восстановило то, что было пересвечено в отдельных кадрах."""
    from .radiometry import luminance, tonemap

    Y = luminance(rad.rgb)
    H, W = Y.shape
    blur = cv2.GaussianBlur(np.nan_to_num(Y), (0, 0), sigmaX=W / 400)
    y0, x0 = np.unravel_index(np.argmax(blur), blur.shape)
    h, w = H // 6, W // 8
    rolled = np.roll(rad.rgb, W // 2 - x0, axis=1)
    top = int(np.clip(y0 - h // 2, 0, H - h))
    crop = rolled[top: top + h, W // 2 - w // 2: W // 2 + w // 2]
    fig, axes = plt.subplots(1, len(evs), figsize=(4 * len(evs), 3.2), dpi=120)
    for ax, ev in zip(axes, evs):
        ax.imshow(tonemap(crop, exposure * 2.0**ev))
        ax.set_title(f"{ev:+d} EV")
        ax.axis("off")
    fig.suptitle("Самая яркая область панорамы при разных экспозициях")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------- этап 3: источники света ----------

_LIGHT_COLORS = [(255, 80, 80), (80, 200, 255), (120, 255, 120), (255, 200, 60), (220, 120, 255), (255, 140, 200), (160, 255, 255), (255, 255, 140)]


def _display_exposure(rgb: np.ndarray, observed: np.ndarray) -> float:
    from .radiometry import auto_exposure

    return auto_exposure(rgb, observed)


def save_detection(path: Path, rgb: np.ndarray, observed: np.ndarray, info: dict, lights) -> None:
    """Панорама с найденными источниками: области цветом, номер у центра, крестик — центр яркого ядра."""
    from .radiometry import tonemap

    H, W = rgb.shape[:2]
    base = to_uint8(tonemap(rgb, _display_exposure(rgb, observed)) * 0.55)[:, :, ::-1].copy()
    label = info["_label"]
    for l in lights:
        color = _LIGHT_COLORS[(l.id - 1) % len(_LIGHT_COLORS)][::-1]
        m = (label == l.id).astype(np.uint8)
        overlay = base.copy()
        overlay[m > 0] = color
        base = cv2.addWeighted(overlay, 0.45, base, 0.55, 0)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(base, contours, -1, color, 2, cv2.LINE_AA)
        x, y = dirs_to_equirect(np.array(l.direction), W, H)
        px, py = dirs_to_equirect(np.array(l.core_direction), W, H)
        cv2.drawMarker(base, (int(px), int(py)), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(base, f"#{l.id}", (int(x) + 14, int(y) - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(base, f"#{l.id}", (int(x) + 14, int(y) - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
    for lat in (40, 0, -40):
        y = int((90 - lat) / 180 * H)
        cv2.line(base, (0, y), (W, y), (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), base, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_detection_histogram(path: Path, info: dict, observed: np.ndarray) -> None:
    """Распределение яркости по телесному углу и порог затравки."""
    from .geometry import solid_angle_map

    s = info["_stops"]
    H, W = s.shape
    sa = solid_angle_map(W, H)
    fig, ax = plt.subplots(figsize=(8.5, 4), dpi=120)
    ax.hist(s[observed], bins=np.linspace(-8, max(6, float(s.max()) + 0.5), 120), weights=sa[observed] / (4 * np.pi) * 100,
            log=True, color="tab:gray")
    ax.axvline(info["seed_stops"], color="tab:red", ls="--", label=f"порог затравки: +{info['seed_stops']} ступ.")
    ax.axvline(0, color="black", lw=0.8, label="медиана сцены")
    ax.set_xlabel("яркость, ступени относительно медианы (×2 на ступень)")
    ax.set_ylabel("% сферы (лог. шкала)")
    ax.set_title("Сколько сферы приходится на каждый уровень яркости")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_light_crops(path: Path, rgb: np.ndarray, observed: np.ndarray, info: dict, lights, max_lights: int = 8) -> None:
    """Каждый источник крупно: слева — обычная экспозиция, справа — на 3 ступени темнее, с контуром области."""
    from .radiometry import tonemap

    if not lights:
        return
    H, W = rgb.shape[:2]
    label = info["_label"]
    exp = _display_exposure(rgb, observed)
    shown = lights[:max_lights]
    fig, axes = plt.subplots(len(shown), 2, figsize=(9, 3.1 * len(shown)), dpi=110, squeeze=False)
    for row, l in zip(axes, shown):
        x, y = dirs_to_equirect(np.array(l.direction), W, H)
        half = int(np.clip(max(l.size_deg) * 1.5 / 360 * W, W / 40, W / 8))
        rolled = np.roll(rgb, W // 2 - int(x), axis=1)
        lab = np.roll(label == l.id, W // 2 - int(x), axis=1)
        top, bottom = int(np.clip(y - half, 0, H)), int(np.clip(y + half, 0, H))
        sl = (slice(top, bottom), slice(W // 2 - half, W // 2 + half))
        for ax, ev, title in [(row[0], 0, "обычная экспозиция"), (row[1], -3, "−3 EV, контур области")]:
            ax.imshow(tonemap(rolled[sl], exp * 2.0**ev))
            if ev:
                ax.contour(lab[sl].astype(float), levels=[0.5], colors="cyan", linewidths=1)
            ax.set_title(f"#{l.id} {l.zone}: {title}", fontsize=9)
            ax.axis("off")
    fig.suptitle("Найденные источники крупно")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------- этап 4: положение ----------

def save_locate_views(path: Path, data: dict, results: list, frames: list[Frame], center, floor_y, ceiling_y, k) -> None:
    """Вид сверху и сбоку: позиции камеры, лучи из кадров на ядро лампы, найденные точки обоими способами."""
    cam = np.array([f.position for f in frames])
    fig, (top, side) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=120)
    top.scatter((cam[:, 0] - center[0]) / k, (cam[:, 2] - center[2]) / k, s=4, c="gray", alpha=0.5, label="камера (кадры)")
    top.plot(0, 0, "kx", ms=9, label="центр съёмки")
    H = data["ceiling_height_m"]
    side.axhline(0, color="saddlebrown", lw=2, label="пол (hit-test)")
    side.axhline(H, color="tab:blue", lw=1, ls="--", label=f"потолок {H} м (введено)")
    side.scatter(np.zeros(len(cam)), (cam[:, 1] - floor_y) / k, s=4, c="gray", alpha=0.5)
    for e, color in zip(results, plt.get_cmap("tab10").colors):
        tri, ceil = e.get("triangulation"), e.get("ceiling")
        if e.get("duplicate_of"):
            continue
        # направление на лампу по горизонтали (по итоговой точке) — ось бокового вида
        ref = np.array(e["position_xr"]) if e.get("position_xr") else center + np.array(e["core_direction"])
        az = ref - center
        az[1] = 0
        az = az / (np.linalg.norm(az) or 1)
        rays, keep = e.get("_rays") or [], e.get("_keep")
        for i, r in enumerate(rays):
            used = keep is None or keep[i]
            end = np.array(tri["position_xr"]) if tri else r.origin + 3 * r.direction
            o, p = (r.origin - center) / k, (end - center) / k
            top.plot([o[0], p[0]], [o[2], p[2]], color=color if used else "lightgray", lw=0.4, alpha=0.5 if used else 0.3)
            side.plot([o @ az, p @ az], [(r.origin[1] - floor_y) / k, (end[1] - floor_y) / k],
                      color=color if used else "lightgray", lw=0.4, alpha=0.5 if used else 0.3)
        for est, marker, name in [(tri, "o", "триангуляция"), (ceil, "s", "луч ∩ потолок")]:
            if not est:
                continue
            weak = est is tri and not tri.get("reliable")
            chosen = (est is tri and e["method"] == "triangulation") or (est is ceil and e["method"] == "ceiling")
            p = (np.array(est["position_xr"]) - center) / k
            style = dict(mfc="none", mec=color, alpha=0.6) if weak else dict(color=color, mec="black")
            label = f"#{e['id']}: {name}" + (" (ненадёжно)" if weak else "") + (" — итог" if chosen else "")
            top.plot(p[0], p[2], marker, ms=11 if chosen else 8, label=label, **style)
            side.plot(p @ az, (np.array(est["position_xr"])[1] - floor_y) / k, marker, ms=11 if chosen else 8, **style)
    top.set_aspect("equal")
    top.set_xlabel("x, м")
    top.set_ylabel("z, м")
    top.set_title("Вид сверху: лучи из кадров на ядро лампы")
    top.legend(fontsize=7, loc="best")
    top.grid(alpha=0.3)
    side.set_xlabel("расстояние по горизонтали в сторону лампы, м")
    side.set_ylabel("высота над полом, м")
    side.set_title("Вид сбоку")
    side.legend(fontsize=7, loc="lower right")
    side.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_locate_frames(path: Path, data: dict, results: list, frames: list[Frame], n_show: int = 6) -> None:
    """Офлайн-проверка «маркером»: найденная 3D-точка лампы, спроецированная в кадры, снятые из разных мест.
    Зелёный круг — ядро, найденное в кадре; красный крестик — проекция итоговой точки."""
    from .locate import _project

    e = next((x for x in results if x.get("position_xr") and x.get("_rays")), None)
    if e is None:
        return
    by_n = {f.n: f for f in frames}
    rays = [r for i, r in enumerate(e["_rays"]) if e["_keep"] is None or e["_keep"][i]]
    if len(rays) > n_show:  # кадры из как можно более разных точек
        O = np.array([r.origin for r in rays])
        chosen = [int(np.argmax(np.linalg.norm(O - O.mean(0), axis=1)))]
        while len(chosen) < n_show:
            dmin = np.min([np.linalg.norm(O - O[c], axis=1) for c in chosen], axis=0)
            chosen.append(int(np.argmax(dmin)))
        rays = [rays[c] for c in chosen]
    P = np.array(e["position_xr"])
    cols = 3
    rows = int(np.ceil(len(rays) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), dpi=110, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rays):
        f = by_n[r.frame]
        img = cv2.imread(str(f.path))[:, :, ::-1]
        uv = _project(f, P)
        cu, cv_ = r.pixel
        half = 140
        x0, y0 = int(np.clip(cu - half, 0, f.K.W - 2 * half)), int(np.clip(cv_ - half, 0, f.K.H - 2 * half))
        ax.imshow(img[y0: y0 + 2 * half, x0: x0 + 2 * half], extent=(x0, x0 + 2 * half, y0 + 2 * half, y0))
        ax.plot(cu, cv_, "o", mfc="none", mec="lime", ms=16, mew=2)
        if uv:
            ax.plot(uv[0], uv[1], "+", color="red", ms=18, mew=2)
        off = (f.position - np.array(data["center_xr"])) / data["units_per_meter"] * 100
        ax.set_title(f"кадр {f.n}: камера смещена на {np.linalg.norm(off):.0f} см", fontsize=9)
    fig.suptitle(f"Лампа #{e['id']}: проекция найденной точки в кадры из разных мест (метод: {e['method']})")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------- этап 5: параметры источников и фон ----------

def save_params_overview(path: Path, data: dict, ex: dict) -> None:
    """Панорама с подписями: тип, цвет (образец), цветовая температура, относительная интенсивность."""
    from .radiometry import tonemap

    rgb, info = ex["rgb"], ex["info"]
    H, W = rgb.shape[:2]
    img = to_uint8(tonemap(rgb, data["display_exposure"]) * 0.6)[:, :, ::-1].copy()
    for l in data["lights"]:
        m = (info["_label"] == l["id"]).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contours, -1, (255, 255, 255), 2, cv2.LINE_AA)
        det = next((d for d in ex["lights_det"] if d.id == l["id"]), None)
        if det is None:
            continue
        x, y = dirs_to_equirect(np.array(det.core_direction), W, H)
        x, y = int(x), int(y)
        swatch = np.array(l.get("color", [1, 1, 1]))
        sw = tuple(int(255 * c) for c in linear_to_srgb_np(swatch)[::-1])
        cv2.rectangle(img, (x + 20, y - 60), (x + 70, y - 10), sw, -1)
        cv2.rectangle(img, (x + 20, y - 60), (x + 70, y - 10), (255, 255, 255), 1)
        lines = [f"#{l['id']} {l['type']}" + (" (ignored)" if l.get("ignored") else "")]
        if l.get("intensity"):
            # сила относительно фона: у ламп — I/E_fon (ед.^2), у окон — освещённость E/E_fon
            lines += [f"{l['cct_k']} K", f"{'I' if l.get('position_xr') else 'E'}/E_fon = {l['ratio_to_ambient']:.3g}"]
        for j, t in enumerate(lines):
            cv2.putText(img, t, (x + 80, y - 45 + 28 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, t, (x + 80, y - 45 + 28 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def save_floor_fit(path: Path, data: dict, ex: dict) -> None:
    """Сила лампы по освещению пола. Слева — «альбедо» пола (яркость, делённая на модель освещения) против
    близости к главной лампе: без ламп оно растёт к лампе, с найденной силой — ровное. Справа — разброс
    «альбедо» в зависимости от предполагаемой силы лампы: минимум — ответ."""
    from .radiometry import luminance

    fit = ex["fit"]
    if fit is None:
        return
    logL = np.log(np.maximum(luminance(fit["L"].astype(np.float32)), 1e-9))
    G = fit["G"]
    g = G[:, 0]
    bins = np.quantile(g, np.linspace(0, 1, 13))
    idx = np.digitize(g, bins[1:-1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=120)
    for r, label, color in [(np.zeros(G.shape[1]), "без ламп (только фон)", "tab:gray"), (fit["r"], "с найденной силой ламп", "tab:red")]:
        res = logL - np.log1p(G @ r)
        res -= np.median(res)
        med = [np.median(res[idx == b]) for b in range(12)]
        gm = [np.median(g[idx == b]) for b in range(12)]
        a1.plot(gm, np.exp(med), "o-", color=color, label=label)
    a1.axhline(1, color="black", lw=0.6)
    a1.set_xlabel("G₁ = cos θ / d² — близость к главной лампе")
    a1.set_ylabel("«альбедо» пола (относительно медианы)")
    a1.set_title(f"Пол: {fit['pixels']} пикселей")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    E = ex["E_up_y"]
    for l, (xs, vals) in enumerate(fit["curves"]):
        lamp = [x for x in data["lights"] if x.get("position_xr")][l]
        a2.plot(xs * E, vals, label=f"лампа #{lamp['id']}")
        a2.axvline(fit["r"][l] * E, ls="--", lw=0.8, color=a2.lines[-1].get_color())
    a2.set_xscale("log")
    a2.set_xlabel("сила лампы I (единицы панорамы × ед. ARCore²)")
    a2.set_ylabel("разброс «альбедо» (медиана |отклонений|, лог.)")
    a2.set_title(f"Минимум разброса — сила лампы (лучше без ламп на {100 * fit['improvement']:.0f} %)")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_ambient(path: Path, data: dict, ex: dict) -> None:
    """Фоновый свет: панорама без ламп и её приближение 9 гармониками."""
    from .geometry import dirs_from_angles, equirect_angles
    from .params import sh_radiance
    from .radiometry import tonemap

    env, sh = ex["env"], np.asarray(data["ambient"]["sh9_rgb"])
    h, w = env.shape[:2]
    lam, phi = equirect_angles(w, h)
    recon = np.maximum(sh_radiance(sh, dirs_from_angles(lam, phi)), 0)
    exp = data["display_exposure"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.8), dpi=120)
    a1.imshow(tonemap(env, exp))
    a1.set_title("Фон: панорама без ядер ламп (env map для отражений)")
    a2.imshow(tonemap(recon, exp))
    a2.set_title("Тот же фон из 9 сферических гармоник (рассеянный свет)")
    for a in (a1, a2):
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_spheres_preview(path: Path, data: dict, ex: dict, size: int = 220) -> None:
    """Предпросмотр: белый матовый шар в точке съёмки — только фон, только лампы, вместе.
    Взгляд — горизонтально, в сторону самой сильной лампы (она сверху-сзади зрителя или сбоку)."""
    from .params import sh_irradiance
    from .radiometry import tonemap

    sh = np.asarray(data["ambient"]["sh9_rgb"])
    center, k = ex["center"], ex["k"]
    lamps = [l for l in data["lights"] if l.get("intensity_rgb") and l.get("position_xr")]
    dirs = [l for l in data["lights"] if l.get("intensity_rgb") and l.get("direction") and not l.get("position_xr")]
    # камера смотрит горизонтально, главный источник — слева от направления взгляда (видны свет и тень)
    main = lamps[0] if lamps else (dirs[0] if dirs else None)
    if main is not None:
        to = np.array(main["position_xr"]) - center if main.get("position_xr") else np.array(main["direction"], float)
        to[1] = 0
        to /= np.linalg.norm(to) or 1
        fwd = np.cross(to, [0, 1, 0])
    else:
        fwd = np.array([0, 0, -1.0])
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    yy, xx = np.mgrid[1:-1:size * 1j, -1:1:size * 1j]
    inside = xx**2 + yy**2 <= 1
    nz = np.sqrt(np.clip(1 - xx**2 - yy**2, 0, 1))
    n = xx[..., None] * right + yy[..., None] * up - nz[..., None] * fwd  # нормаль, обращённая к зрителю
    radius = 0.15 * k
    p = center + radius * n
    albedo = 0.8
    E_amb = np.maximum(sh_irradiance(sh, n), 0)
    E_lamp = np.zeros_like(E_amb)
    for l in lamps:
        v = np.array(l["position_xr"]) - p
        d = np.linalg.norm(v, axis=-1, keepdims=True)
        cos = np.maximum((n * v).sum(-1, keepdims=True) / d, 0)
        E_lamp += np.array(l["intensity_rgb"]) * cos / d**2
    for l in dirs:  # окна: направленный свет, освещённость E·cos θ
        E_lamp += np.array(l["intensity_rgb"]) * np.maximum((n * np.array(l["direction"])).sum(-1, keepdims=True), 0)
    exp = data["display_exposure"]
    imgs = [albedo / np.pi * E_amb, albedo / np.pi * E_lamp, albedo / np.pi * (E_amb + E_lamp)]
    titles = ["только фон (гармоники)", "только лампы и окна", "вместе"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), dpi=120)
    for a, im, t in zip(axes, imgs, titles):
        rgb = tonemap(np.where(inside[..., None], im, 0), exp)
        rgb[~inside] = 0.15
        a.imshow(rgb)
        a.set_title(t)
        a.axis("off")
    fig.suptitle("Белый матовый шар в точке съёмки при найденном освещении")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------- уточнение поворотов ----------

def save_refine_corrections(path: Path, frames: list[Frame], corr: np.ndarray, seg: np.ndarray, linked: np.ndarray) -> None:
    """Насколько пришлось повернуть каждый кадр относительно ARCore: курс и полный угол."""
    from .refine import angle_deg, yaw_deg

    n = np.array([f.n for f in frames])
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
    ax.plot(n, yaw_deg(corr), ".", ms=4, label="поправка курса, °")
    ax.plot(n, angle_deg(corr), ".", ms=3, alpha=0.6, label="полный угол поправки, °")
    if (~linked).any():
        ax.plot(n[~linked], angle_deg(corr)[~linked], "x", color="tab:red", label="без совпадений: поправка соседей или исключён")
    for k in np.nonzero(np.diff(seg))[0]:
        ax.axvline((n[k] + n[k + 1]) / 2, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("номер кадра (пунктир — сброс карты ARCore)")
    ax.set_ylabel("градусы")
    ax.set_title("Поправка ориентации кадров по изображению относительно ARCore")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_refine_residuals(path: Path, res_arcore: np.ndarray, res_seg: np.ndarray, res_refined: np.ndarray) -> None:
    """Расхождение лучей на одну и ту же точку в двух кадрах: до и после уточнения."""
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    bins = np.logspace(-2, 2, 60)
    for r, label in [(res_arcore, "позы ARCore"), (res_seg, "после выравнивания сегментов"), (res_refined, "после уточнения")]:
        ax.hist(np.clip(r, 1e-2, 99), bins=bins, histtype="step", lw=1.5, label=f"{label}: медиана {np.median(r):.2f}°")
    ax.set_xscale("log")
    ax.set_xlabel("расхождение лучей, ° (лог. шкала)")
    ax.set_ylabel("пар точек")
    ax.set_title("Насколько согласованы кадры")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_matches(path: Path, fa: Frame, fb: Frame, pts_a: np.ndarray, pts_b: np.ndarray, max_lines: int = 150) -> None:
    """Два кадра рядом и линии между совпавшими особыми точками (inliers RANSAC)."""
    a = cv2.imread(str(fa.path))
    b = cv2.imread(str(fb.path))
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h, a.shape[1] + b.shape[1], 3), np.uint8)
    canvas[: a.shape[0], : a.shape[1]] = a
    canvas[: b.shape[0], a.shape[1]:] = b
    rng = np.random.default_rng(0)
    idx = rng.choice(len(pts_a), min(max_lines, len(pts_a)), replace=False)
    for k in idx:
        color = tuple(int(c) for c in rng.integers(64, 255, 3))
        p = tuple(np.round(pts_a[k]).astype(int))
        q = tuple(np.round(pts_b[k] + [a.shape[1], 0]).astype(int))
        cv2.line(canvas, p, q, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, q, 3, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"kadr {fa.n} <-> kadr {fb.n}: {len(pts_a)} sovpadenij", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
