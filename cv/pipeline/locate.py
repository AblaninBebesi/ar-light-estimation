"""Этап 4: положение источников света в пространстве.

Панорама даёт только направление на лампу. Расстояние находим двумя независимыми способами:

А. Пересечение луча с потолком. Высоту потолка вводит пользователь (метры; переводим в единицы ARCore
   множителем k из web/src/device.js), отсчитываем от пола, найденного hit-test во время съёмки
   (а не от y = 0 local-floor — ноль ARCore с полом не совпадает). Луч — из центра панорамы.
   Не годится для источников у горизонта: луч почти параллелен потолку.

Б. Триангуляция по кадрам. Камера во время съёмки сдвигается на 10–40 см, и лампа видна из разных точек.
   В каждом кадре находим пересвеченное ядро лампы рядом с ожидаемым местом, строим луч из позиции камеры
   через центр ядра и ищем точку, ближайшую ко всем лучам: p = (Σ Aᵢ)⁻¹ Σ Aᵢ oᵢ, Aᵢ = I − dᵢdᵢᵀ.
   Выбросы (не та лампочка, блик) отсеиваются по расстоянию до точки. Не зависит ни от высоты потолка,
   ни от масштаба k — поэтому заодно проверяет их.

Позиции камеры — от ARCore (поворот — уточнённый, этап 1). Если ARCore сбрасывал карту, берём только
самый большой сегмент: позиции разных сегментов в разных системах координат.

Запуск (из папки cv):  python -m pipeline.locate ../data/sessions/<id> [--ceiling-height 2.7]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .session import Frame, load_session, select_frames, split_segments


# ---------- пол ----------

def estimate_floor(samples: list, gap: float = 0.10) -> tuple[float | None, list[dict]]:
    """Высота пола по точкам hit-test: разбиваем высоты на кластеры (разрыв > gap) и берём самый
    населённый из нижних — верхние кластеры обычно кровать, стол, диван."""
    if not samples:
        return None, []
    y = np.sort(np.array(samples)[:, 1])
    clusters, start = [], 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] - y[i - 1] > gap:
            clusters.append(y[start:i])
            start = i
    info = [{"median_y": round(float(np.median(c)), 3), "points": int(len(c))} for c in clusters]
    # кластеры из пары точек — случайные попадания, их не считаем
    solid = [c for c in clusters if len(c) >= max(5, 0.1 * len(y))] or clusters
    lowest = min(np.median(c) for c in solid)
    lower = [c for c in solid if np.median(c) < lowest + 0.3]
    best = max(lower, key=len)
    return float(np.median(best)), info


# ---------- А: пересечение с потолком ----------

def ceiling_point(origin: np.ndarray, d: np.ndarray, ceiling_y: float, min_dy: float = 0.2) -> np.ndarray | None:
    if d[1] < min_dy:
        return None
    t = (ceiling_y - origin[1]) / d[1]
    return origin + t * d if t > 0 else None


# ---------- Б: триангуляция ----------

@dataclass
class Ray:
    frame: int
    origin: np.ndarray
    direction: np.ndarray
    pixel: tuple[float, float]


def _project(frame: Frame, X: np.ndarray):
    Xc = frame.R.T @ (X - frame.position)
    if Xc[2] >= -1e-6:
        return None
    K = frame.K
    return K.cx + K.fx * Xc[0] / -Xc[2], K.cy - K.fy * Xc[1] / -Xc[2]


def find_core_rays(frames: list[Frame], target: np.ndarray, radius_px: float = 120, min_pixels: int = 4,
                   clip_level: int = 245, gains: dict | None = None, threshold: float | None = None) -> list[Ray]:
    """В каждом кадре, где ожидаемое место лампы внутри кадра, берём яркую область (связную, целиком),
    у которой больше всего пикселей в радиусе radius_px от ожидаемого места, и строим луч через её центр.

    Важно брать область целиком, а не обрезать окном вокруг ожидаемой точки: иначе центр тянется к самой
    ожидаемой точке и триангуляция подтверждает сама себя. Если область касается края кадра, её центр
    смещён — такой кадр пропускаем.

    Если известны усиления кадров (этап 2) и порог threshold в единицах HDR-панорамы, яркая область —
    это «яркость сцены ≥ threshold», одинаково для всех кадров. Иначе — просто пересвет, но его размер
    зависит от экспозиции кадра (камера убавила усиление — пятно сжалось), и центр «гуляет».
    Пересвеченный пиксель доказывает L ≥ clip / g; если это меньше порога, кадр для данного порога
    неоднозначен и пропускается."""
    from .radiometry import CLIP, luminance, srgb_to_linear

    clip_lin = float(srgb_to_linear(np.array(CLIP)))
    rays = []
    for f in frames:
        uv = _project(f, target)
        if uv is None:
            continue
        u, v = uv
        if not (0 <= u < f.K.W and 0 <= v < f.K.H):
            continue
        img = cv2.imread(str(f.path), cv2.IMREAD_COLOR)
        sat_px = img.max(axis=2) >= clip_level
        if gains is not None and threshold is not None and str(f.n) in gains:
            g = float(2.0 ** luminance(np.array(gains[str(f.n)], np.float32)))
            L = luminance(srgb_to_linear(img[:, :, ::-1].astype(np.float32) / 255)) / g
            bright = (L >= threshold) | (sat_px & (clip_lin / g >= threshold))
            ambiguous = sat_px & (clip_lin / g < threshold)
        else:
            bright, ambiguous = sat_px, np.zeros_like(sat_px)
        sat = bright.astype(np.uint8)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(sat, connectivity=8)
        if n <= 1:
            continue
        yy, xx = np.mgrid[0: f.K.H, 0: f.K.W]
        near = (xx + 0.5 - u) ** 2 + (yy + 0.5 - v) ** 2 <= radius_px**2
        counts = np.bincount(lab[near & (lab > 0)], minlength=n)
        best = int(np.argmax(counts))
        if best == 0 or counts[best] < min_pixels:
            continue
        x, y, w, h, area = stats[best]
        if x <= 1 or y <= 1 or x + w >= f.K.W - 1 or y + h >= f.K.H - 1:
            continue  # обрезана краем кадра
        if ambiguous.any():
            ring = cv2.dilate((lab == best).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if (ring & ambiguous).any():
                continue  # рядом пересвет, про который неизвестно, выше ли он порога
        cu, cv_ = float(cent[best][0] + 0.5), float(cent[best][1] + 0.5)
        K = f.K
        ray_c = np.array([(cu - K.cx) / K.fx, -(cv_ - K.cy) / K.fy, -1.0])
        d = f.R @ (ray_c / np.linalg.norm(ray_c))
        rays.append(Ray(f.n, f.position.copy(), d, (cu, cv_)))
    return rays


def triangulate(rays: list[Ray], max_iter: int = 3) -> dict | None:
    if len(rays) < 3:
        return None
    keep = np.ones(len(rays), bool)
    O = np.array([r.origin for r in rays])
    D = np.array([r.direction for r in rays])
    p = None
    for _ in range(max_iter + 1):
        A = np.eye(3)[None] - D[keep, :, None] * D[keep, None, :]
        S = A.sum(0)
        p = np.linalg.solve(S, np.einsum("nij,nj->i", A, O[keep]))
        v = p - O
        dist = np.linalg.norm(v - (v * D).sum(1, keepdims=True) * D, axis=1)  # расстояние от точки до каждого луча
        thr = max(3 * np.median(dist[keep]), 0.02)
        new_keep = dist <= thr
        if new_keep.sum() < 3 or (new_keep == keep).all():
            break
        keep = new_keep
    in_front = ((p - O[keep]) * D[keep]).sum(1) > 0
    A = np.eye(3)[None] - D[keep, :, None] * D[keep, None, :]
    sigma2 = float(np.mean(dist[keep] ** 2))
    cov = sigma2 * np.linalg.inv(A.sum(0)) * len(D[keep]) / max(len(D[keep]) - 2, 1)
    # наибольший угол между лучами — насколько «стереоскопична» триангуляция
    Dk = D[keep]
    max_angle = float(np.degrees(np.arccos(np.clip((Dk @ Dk.T).min(), -1, 1))))
    return {
        "point": p,
        "rays_used": int(keep.sum()),
        "rays_total": len(rays),
        "keep": keep,
        "ray_distance_median": float(np.median(dist[keep])),
        "max_ray_angle_deg": max_angle,
        "std_axes": np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0)),
        "all_in_front": bool(in_front.all()),
    }


# ---------- запуск ----------

def locate_session(session_dir: Path, ceiling_height_m: float = 2.7, log=print) -> dict:
    session = load_session(session_dir)
    frames, _ = select_frames(session.frames)
    if session.data.get("_refined"):
        frames = [f for f in frames if f.refined]
    seg = split_segments(frames)
    main = int(np.argmax(np.bincount(seg)))
    frames = [f for f, s in zip(frames, seg) if s == main]
    k = session.units_per_meter
    det = json.loads((session.out_dir / "lights_detected.json").read_text(encoding="utf-8"))
    radiometry_file = session.out_dir / "radiometry.json"
    gains = json.loads(radiometry_file.read_text(encoding="utf-8"))["log2_gain"] if radiometry_file.exists() else None
    median_Y = det.get("median_luminance")

    center = np.mean([f.position for f in frames], axis=0)
    floor_y, floor_clusters = estimate_floor(session.data.get("floorSamples") or [])
    # Проверка правдоподобия: снимают стоя или сидя, планшет в руках — камера на 0,8–2 м над полом.
    # Если ниже, hit-test попал на мебель (в обеих дневных съёмках ar.html все точки легли на кровать,
    # 0,65 м), и лампы «по потолку» уехали бы на столько же вверх и дальше.
    plausible = lambda y: 0.8 <= (center[1] - y) / k <= 2.0  # noqa: E731
    floor_method = "hit_test"
    if floor_y is not None and not plausible(floor_y):
        log(f"  ! точки hit-test на высоте y = {floor_y:.3f} — камера над ними лишь на {(center[1] - floor_y) / k:.2f} м: "
            "это мебель, а не пол")
        floor_y = None
    if floor_y is None and plausible(0.0):
        floor_y, floor_method = 0.0, "local_floor_origin"  # ARCore ставит начало local-floor на свою оценку пола
        log("  пол — начало координат local-floor (оценка ARCore)")
    if floor_y is None:
        floor_y, floor_method = float(center[1] - 1.3 * k), "assumed_camera_height"
        log("  ! пола нет — считаем, что камера была на высоте 1,3 м")
    ceiling_y = floor_y + ceiling_height_m * k
    cam_h = (center[1] - floor_y) / k
    log(f"Сессия {session.id}: кадров {len(frames)} (сегмент {main} из {seg.max() + 1}), k = {k}")
    log(f"  пол y = {floor_y:.3f} (кластеры высот hit-test: {floor_clusters}); камера в среднем на {cam_h:.2f} м над полом")
    log(f"  потолок: {ceiling_height_m} м → y = {ceiling_y:.3f} в единицах ARCore")

    def to_m(p):
        """Единицы ARCore → метры относительно точки пола под центром съёмки (x, высота, z)."""
        return [round(float((p[0] - center[0]) / k), 3), round(float((p[1] - floor_y) / k), 3), round(float((p[2] - center[2]) / k), 3)]

    results = []
    for L in det["lights"]:
        d = np.array(L["core_direction"], float)
        d /= np.linalg.norm(d)
        cp = ceiling_point(center, d, ceiling_y)
        target = cp if cp is not None else center + 3.0 * k * d
        # порог — на ступень ниже пика лампы (для пересвеченной лампы пик — нижняя граница), в единицах панорамы
        threshold = median_Y * 2.0 ** (L["peak_stops"] - 1.0) if (gains and median_Y) else None
        rays = find_core_rays(frames, target, gains=gains, threshold=threshold)
        tri = triangulate(rays)
        entry = {"id": L["id"], "zone": L["zone"], "core_direction": L["core_direction"],
                 "ceiling": None, "triangulation": None}
        if cp is not None:
            entry["ceiling"] = {"position_xr": [round(float(x), 4) for x in cp], "position_m": to_m(cp),
                                "distance_m": round(float(np.linalg.norm(cp - center) / k), 3)}
        tri_ok = False
        if tri is not None:
            p = tri["point"]
            dist = float(np.linalg.norm(p - center))
            # на синтетике триангуляция с ≥ 7 лучами и базой ≥ 10° давала ошибку 0,1–0,3 см;
            # при угле в несколько градусов ошибка в полградуса уже сдвигает точку на десятки сантиметров
            tri_ok = bool(tri["rays_used"] >= 4 and tri["max_ray_angle_deg"] >= 8 and tri["all_in_front"]
                          and dist / k >= 0.5 and tri["std_axes"].max() <= 0.1 * dist)
            entry["triangulation"] = {
                "position_xr": [round(float(x), 4) for x in p], "position_m": to_m(p),
                "distance_m": round(dist / k, 3), "rays_used": tri["rays_used"], "rays_total": tri["rays_total"],
                "max_ray_angle_deg": round(tri["max_ray_angle_deg"], 1),
                "ray_distance_median_cm": round(100 * tri["ray_distance_median"] / k, 1),
                "std_max_cm": round(float(100 * tri["std_axes"].max() / k), 1), "reliable": tri_ok,
                "frames_used": [r.frame for r, kp in zip(rays, tri["keep"]) if kp],
            }
            # независимая проверка масштаба: какой была бы высота потолка, если лампа на потолке
            entry["triangulation"]["implied_ceiling_height_m"] = round(float((p[1] - floor_y) / k), 2)
        # Большие светлые области (окно, небо на балконе) — не точка на потолке: их свет приходит с широкой площади,
        # и этап 5 делает из них направленный свет. Окна обычно у горизонта и с потолком не пересекались, а небо
        # на балконе (2026-11-28_18-31, центр на 29°) пересекалось — и становилось «лампой» в 52 раза ярче фона.
        is_area = any("окно" in f for f in L.get("flags", []))
        if is_area:
            entry["method"], pos = "direction_only", None
            entry["area_source"] = True
        elif tri_ok:
            entry["method"], pos = "triangulation", np.array(entry["triangulation"]["position_xr"])
        elif cp is not None:
            entry["method"], pos = "ceiling", cp
        else:
            entry["method"], pos = "direction_only", None
        entry["position_xr"] = [round(float(x), 4) for x in pos] if pos is not None else None
        entry["position_m"] = to_m(pos) if pos is not None else None
        if entry["ceiling"] and entry["triangulation"]:
            gap = np.linalg.norm(np.array(entry["ceiling"]["position_xr"]) - np.array(entry["triangulation"]["position_xr"])) / k
            entry["methods_disagree_cm"] = round(float(100 * gap), 1)
        entry["_rays"] = rays
        entry["_keep"] = tri["keep"] if tri else None
        results.append(entry)

        msg = f"  #{L['id']} ({L['zone']}): "
        if entry["ceiling"]:
            msg += f"потолок → {entry['ceiling']['position_m']} м (дальность {entry['ceiling']['distance_m']} м); "
        if entry["triangulation"]:
            t = entry["triangulation"]
            msg += (f"триангуляция → {t['position_m']} м по {t['rays_used']}/{t['rays_total']} лучам, угол {t['max_ray_angle_deg']}°, "
                    f"±{t['std_max_cm']} см{'' if t['reliable'] else ' (ненадёжно)'}; высота лампы {t['implied_ceiling_height_m']} м")
        else:
            msg += f"триангуляция: мало лучей ({len(rays)})"
        log(msg + f" ⇒ {entry['method']}")

    # Дубли: при смещениях камеры одна лампа может оставить на панораме два пятна дальше merge_deg.
    # Если итоговые точки ближе 30 см (60 см, когда хоть одна получена «по потолку» — у таких своя
    # погрешность 10–25 см) — это одна лампа; оставляем лучше определённую. Но только если и с точки
    # съёмки пятна видны почти в одном направлении (< 10°): у дубля расхождение — несколько градусов,
    # а отдельные споты кольцом под потолком в 40–60 см друг от друга видны в 15–25° (сессия 18-09).
    def quality(e):
        t = e.get("triangulation") or {}
        return (e["method"] == "triangulation", t.get("rays_used", 0), -e["id"])

    def angle_deg(a, b):
        da = np.array(a["position_xr"]) - center
        db = np.array(b["position_xr"]) - center
        return float(np.degrees(np.arccos(np.clip(da @ db / np.linalg.norm(da) / np.linalg.norm(db), -1, 1))))

    for i, a in enumerate(results):
        for b in results:
            if b is a or b.get("duplicate_of") or a.get("duplicate_of") or not a["position_xr"] or not b["position_xr"]:
                continue
            radius = 0.3 if a["method"] == b["method"] == "triangulation" else 0.6
            if np.linalg.norm(np.array(a["position_xr"]) - np.array(b["position_xr"])) / k < radius and angle_deg(a, b) < 10:
                worse, better = (a, b) if quality(a) < quality(b) else (b, a)
                worse["duplicate_of"] = better["id"]
                log(f"  #{worse['id']} — дубль #{better['id']} (точки ближе {int(radius * 100)} см)")

    data = {
        "session": session.id, "units_per_meter": k, "ceiling_height_m": ceiling_height_m,
        "floor_y_xr": round(floor_y, 4), "floor_method": floor_method, "floor_clusters": floor_clusters,
        "center_xr": [round(float(x), 4) for x in center], "camera_height_m": round(float(cam_h), 3),
        "coordinates": "position_xr — единицы ARCore в системе мира съёмки (уточнённые повороты); "
                       "position_m — метры: x, z от центра съёмки, вторая координата — высота над полом",
        "lights": [{k_: v for k_, v in e.items() if not k_.startswith("_")} for e in results],
    }
    return data, results, frames, center, floor_y, ceiling_y


def main(argv=None):
    from . import viz

    ap = argparse.ArgumentParser(description="Этап 4: положение источников света")
    ap.add_argument("session", type=Path)
    ap.add_argument("--ceiling-height", type=float, default=2.7, help="высота потолка, м")
    args = ap.parse_args(argv)
    data, results, frames, center, floor_y, ceiling_y = locate_session(args.session, args.ceiling_height)
    out = args.session / "out"
    k = data["units_per_meter"]
    viz.save_locate_views(out / "locate_views.png", data, results, frames, center, floor_y, ceiling_y, k)
    viz.save_locate_frames(out / "locate_frames.jpg", data, results, frames)
    truth = out / "true_lights_3d.json"
    if truth.exists():
        T = json.loads(truth.read_text(encoding="utf-8"))
        data["vs_truth"] = []
        for t in T:
            tp = np.array(t["position"])
            best = min(results, key=lambda e: np.linalg.norm(np.array(e["position_xr"] or [1e9] * 3) - tp))
            row = {"truth": t["name"], "found_id": best["id"], "method": best["method"]}
            for m in ("ceiling", "triangulation"):
                if best[m]:
                    row[f"{m}_error_cm"] = round(float(100 * np.linalg.norm(np.array(best[m]["position_xr"]) - tp) / k), 1)
            data["vs_truth"].append(row)
        print("  сравнение с истиной:", data["vs_truth"])
    (out / "lights_3d.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out / 'lights_3d.json'}")


if __name__ == "__main__":
    main()
