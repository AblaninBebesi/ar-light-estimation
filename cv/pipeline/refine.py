"""Уточнение поворотов кадров по изображению.

ARCore даёт ориентацию каждого кадра, но при потере отслеживания пересобирает карту, и куски съёмки
оказываются повёрнуты друг относительно друга (на «Гостиной» — примерно на 30° по курсу). Повороты
уточняются по самим кадрам:

1. Особые точки SIFT в каждом кадре.
2. Пары-кандидаты: кадры, которые по позам ARCore (с запасом) могут перекрываться, и соседние по времени.
3. Для пары: сопоставление дескрипторов (тест Лоу), затем RANSAC для модели «чистое вращение»
   b ≈ R·a, где a, b — лучи на одну и ту же точку в системах двух камер (гипотеза — по 2 точкам),
   и уточнение по всем inliers методом Кабша.
4. Сегменты между сбросами ARCore выравниваются целиком — по парам кадров «через сброс».
   Сила тяжести у ARCore надёжна (акселерометр), поэтому поправка сегмента — поворот вокруг вертикали.
5. Совместное уточнение поворотов всех кадров (bundle adjustment только по вращениям):
   минимизируем расхождение лучей R_i·a − R_j·b по всем inliers с робастной функцией потерь Коши,
   масштаб которой постепенно уменьшается; плюс «гравитация» из ARCore (наклон камеры) и фиксация
   опорного кадра (общий поворот всей сцены ничем не определён).

Запуск (из папки cv):  python -m pipeline.refine ../data/sessions/<id>
Результат — out/refined_rotations.json; pipeline.panorama подхватывает его автоматически.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .session import REFINED_FILE, Frame, load_session, select_frames, split_segments

I3 = np.eye(3)
UP = np.array([0.0, 1.0, 0.0])


# ---------- вращения ----------

def skew(v: np.ndarray) -> np.ndarray:
    """Матрица векторного произведения: skew(v) @ x = v × x. Работает и для массива N×3."""
    v = np.asarray(v, dtype=np.float64)
    z = np.zeros(v.shape[:-1])
    return np.stack(
        [np.stack([z, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], z, -v[..., 0]], -1), np.stack([-v[..., 1], v[..., 0], z], -1)],
        -2,
    )


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Вектор поворота (N×3) → матрицы N×3×3 (формула Родрига)."""
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    small = th < 1e-9
    a = np.where(small, 1.0, np.sin(th) / np.where(small, 1.0, th))
    b = np.where(small, 0.5, (1 - np.cos(th)) / np.where(small, 1.0, th**2))
    return I3 + a * K + b * (K @ K)


def angle_deg(R: np.ndarray) -> np.ndarray:
    """Угол поворота матрицы (или массива матриц), в градусах."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def yaw_deg(R: np.ndarray) -> np.ndarray:
    """Курсовая составляющая поворота (вокруг вертикали y мира), в градусах."""
    return np.degrees(np.arctan2(R[..., 0, 2] - R[..., 2, 0], R[..., 0, 0] + R[..., 2, 2]))


def rot_y(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def kabsch(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Поворот R, минимизирующий Σ w·|R·a − b|² (a, b — N×3)."""
    H = (a * (w[:, None] if w is not None else 1.0)).T @ b
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def chordal_mean(Rs: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Среднее вращение: проекция взвешенной суммы матриц на SO(3)."""
    S = (Rs * (w[:, None, None] if w is not None else 1.0)).sum(0)
    U, _, Vt = np.linalg.svd(S)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


# ---------- особые точки и пары ----------

@dataclass
class Features:
    pts: np.ndarray  # N×2, пиксели OpenCV (центр пикселя — целые координаты)
    desc: np.ndarray  # N×128
    rays: np.ndarray  # N×3, единичные лучи в системе камеры (−z вперёд, y вверх)


def rays_from_pixels(pts: np.ndarray, f: Frame) -> np.ndarray:
    K = f.K
    u, v = pts[:, 0] + 0.5, pts[:, 1] + 0.5  # → непрерывные координаты проекта
    r = np.stack([(u - K.cx) / K.fx, -(v - K.cy) / K.fy, -np.ones(len(u))], axis=1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def detect_features(frames: list[Frame], n_features: int = 1200, contrast: float = 0.015, log=print) -> list[Features]:
    # Порог контраста ниже стандартного (0.04): на однотонном потолке иначе находится по 30–40 точек.
    # Лишние слабые точки на текстурных кадрах отсекает ограничение n_features (берутся самые сильные).
    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=contrast)
    out = []
    for k, f in enumerate(frames, 1):
        gray = cv2.imread(str(f.path), cv2.IMREAD_GRAYSCALE)
        kp, desc = sift.detectAndCompute(gray, None)
        pts = np.array([p.pt for p in kp], dtype=np.float64).reshape(-1, 2)
        if desc is None:
            desc = np.zeros((0, 128), np.float32)
        out.append(Features(pts, desc, rays_from_pixels(pts, f)))
        if k % 50 == 0:
            log(f"  особые точки: {k}/{len(frames)}")
    return out


def candidate_pairs(frames: list[Frame], seg: np.ndarray, max_angle_deg: float = 65.0, k_nearest: int = 12,
                    temporal: int = 2, cross_angle_deg: float = 95.0, k_cross: int = 5):
    """Пары кадров, которые стоит сопоставлять:
    * близкие по направлению взгляда (по позам ARCore) внутри любых сегментов и соседние по времени;
    * отдельно — ближайшие кадры из каждого другого сегмента, с большим запасом по углу: позы разных
      сегментов могут расходиться на десятки градусов, а без этих пар сегменты не связать."""
    fwd = np.array([f.forward for f in frames])
    cos = fwd @ fwd.T
    lim = np.cos(np.radians(max_angle_deg))
    lim_cross = np.cos(np.radians(cross_angle_deg))
    pairs = set()
    for i in range(len(frames)):
        order = np.argsort(-cos[i])
        taken = 0
        for j in order:
            if j == i:
                continue
            if cos[i, j] < lim or taken >= k_nearest:
                break
            pairs.add((min(i, j), max(i, j)))
            taken += 1
        for dt in range(1, temporal + 1):
            if i + dt < len(frames):
                pairs.add((i, i + dt))
        for s in np.unique(seg):
            if s == seg[i]:
                continue
            others = np.nonzero((seg == s) & (cos[i] > lim_cross))[0]
            for j in others[np.argsort(-cos[i, others])][:k_cross]:
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def ransac_rotation(a: np.ndarray, b: np.ndarray, thresh_deg: float, iters: int, rng: np.random.Generator):
    """RANSAC для b ≈ R·a (a, b — N×3 единичные лучи). Возвращает (R, маска inliers)."""
    n = len(a)
    i1, i2 = rng.integers(0, n, iters), rng.integers(0, n, iters)
    A = np.stack([a[i1], a[i2]], axis=1)
    B = np.stack([b[i1], b[i2]], axis=1)
    H = np.einsum("kni,knj->kij", A, B)
    U, _, Vt = np.linalg.svd(H)
    V, Ut = np.transpose(Vt, (0, 2, 1)), np.transpose(U, (0, 2, 1))
    D = np.tile(I3, (iters, 1, 1))
    D[:, 2, 2] = np.sign(np.linalg.det(V @ Ut))
    R = V @ D @ Ut
    thr = 2 * np.sin(np.radians(thresh_deg) / 2)  # угол → длина хорды
    err = np.linalg.norm(np.einsum("kij,nj->kni", R, a) - b[None], axis=2)
    count = (err < thr).sum(axis=1)
    count[i1 == i2] = 0
    inl = err[np.argmax(count)] < thr
    Rb = R[np.argmax(count)]
    for _ in range(3):
        if inl.sum() < 3:
            break
        Rb = kabsch(a[inl], b[inl])
        inl = np.linalg.norm(a @ Rb.T - b, axis=1) < thr
    return Rb, inl


@dataclass
class PairMatch:
    i: int
    j: int
    R_ji: np.ndarray  # b ≈ R_ji·a: из системы камеры i в систему камеры j
    n_matches: int
    n_inliers: int
    a: np.ndarray  # лучи inliers в системе камеры i (не больше max_keep)
    b: np.ndarray  # те же точки в системе камеры j
    pts_i: np.ndarray = field(repr=False, default=None)
    pts_j: np.ndarray = field(repr=False, default=None)


def match_pairs(feats: list[Features], pairs, seg: np.ndarray, ratio: float = 0.75, thresh_deg: float = 0.6,
                min_inliers: int = 20, min_inliers_cross: int = 10, max_keep: int = 80, seed: int = 0,
                log=print) -> list[PairMatch]:
    """Пары через сброс ARCore принимаются и с меньшим числом совпадений (min_inliers_cross):
    на однотонном потолке точек мало, а от ложных связей защищают проверки в align_segments."""
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rng = np.random.default_rng(seed)
    result = []
    for k, (i, j) in enumerate(pairs, 1):
        fi, fj = feats[i], feats[j]
        need = min_inliers_cross if seg[i] != seg[j] else min_inliers
        if len(fi.desc) < need or len(fj.desc) < need:
            continue
        knn = matcher.knnMatch(fi.desc, fj.desc, k=2)
        good = np.array([(m.queryIdx, m.trainIdx) for m, *rest in knn if rest and m.distance < ratio * rest[0].distance])
        if len(good) < need:
            continue
        a, b = fi.rays[good[:, 0]], fj.rays[good[:, 1]]
        R, inl = ransac_rotation(a, b, thresh_deg, 256, rng)
        if inl.sum() < need:
            continue
        idx = np.nonzero(inl)[0]
        if len(idx) > max_keep:
            idx = rng.choice(idx, max_keep, replace=False)
        result.append(PairMatch(i, j, R, len(good), int(inl.sum()), a[idx], b[idx],
                                fi.pts[good[inl, 0]], fj.pts[good[inl, 1]]))
        if k % 500 == 0:
            log(f"  пары: {k}/{len(pairs)}, принято {len(result)}")
    return result


# ---------- выравнивание сегментов ----------

def align_segments(R0: np.ndarray, seg: np.ndarray, matches: list[PairMatch], min_frames: int = 5,
                   min_pairs: int = 3) -> tuple[np.ndarray, list[dict]]:
    """Поправка C_s для каждого сегмента (R_i = C_s·R0_i). Из пары i∈a, j∈b: C_bᵀ·C_a = R0_j·R_ji·R0_iᵀ.
    Поправку берём только по курсу (тяжесть у ARCore надёжна); наклонную часть выводим для контроля.

    Защита от ложных связей (симметричные плафоны, однотонный потолок):
    * сегменты меньше min_frames кадров не связываем — это кадры перед сбросом, ARCore в них «плывёт»;
    * связь сегментов — только если согласны хотя бы min_pairs независимых пар."""
    n_seg = seg.max() + 1
    sizes = np.bincount(seg, minlength=n_seg)
    est: dict[tuple[int, int], list] = {}
    for m in matches:
        sa, sb = seg[m.i], seg[m.j]
        if sa == sb or sizes[sa] < min_frames or sizes[sb] < min_frames:
            continue
        M = R0[m.j] @ m.R_ji @ R0[m.i].T  # C_bᵀ·C_a
        if sa > sb:
            sa, sb, M = sb, sa, M.T
        est.setdefault((sa, sb), []).append((M, m.n_inliers))

    edges = {}
    diag = []
    for key, lst in sorted(est.items()):
        Ms = np.array([x[0] for x in lst])
        w = np.array([x[1] for x in lst], float)
        info = {"segments": [int(key[0]), int(key[1])], "pairs": len(lst), "yaws": [round(float(y), 1) for y in yaw_deg(Ms)][:12]}
        diag.append(info)
        # 1) гравитация после сброса сохраняется → верная поправка — поворот вокруг вертикали;
        #    оценки с заметным наклоном — ложные совпадения
        tilt = angle_deg(np.einsum("kji,kjl->kil", np.array([rot_y(y) for y in yaw_deg(Ms)]), Ms))
        info["tilts"] = [round(float(t), 1) for t in tilt][:12]
        Ms, w = Ms[tilt < 4], w[tilt < 4]
        info["after_tilt_filter"] = len(Ms)
        if len(Ms) < 2:
            continue
        # 2) согласие: оценка, рядом с которой (в пределах 4°) больше всего других, и её «сторонники»
        D = angle_deg(np.einsum("aji,bjk->abik", Ms, Ms))
        support = (D < 4) @ w
        keep = D[np.argmax(support)] < 4
        info["consensus"] = int(keep.sum())
        if keep.sum() < min_pairs:
            continue
        mean = chordal_mean(Ms[keep], w[keep])
        dev = angle_deg(np.einsum("kji,jl->kil", Ms[keep], mean))
        info["yaw_deg"] = round(float(yaw_deg(mean)), 2)
        edges[key] = {"M": mean, "pairs": int(keep.sum()), "of": len(lst), "inliers": int(w[keep].sum()), "spread_deg": float(np.median(dev))}
    align_segments.last_diagnostics = diag

    root = int(np.argmax(sizes))
    C = [None] * n_seg
    C[root] = I3.copy()
    # обход по самым надёжным связям (максимальное остовное дерево по числу inliers)
    while True:
        best = None
        for (sa, sb), e in edges.items():
            if (C[sa] is None) == (C[sb] is None):
                continue
            if best is None or e["inliers"] > best[2]["inliers"]:
                best = (sa, sb, e)
        if best is None:
            break
        sa, sb, e = best
        if C[sa] is not None:  # C_b = C_a·Mᵀ
            C[sb] = C[sa] @ e["M"].T
        else:  # C_a = C_b·M
            C[sa] = C[sb] @ e["M"]
    report = []
    for s in range(n_seg):
        connected = C[s] is not None
        Cs = C[s] if connected else I3
        yaw = float(yaw_deg(Cs))
        tilt = float(angle_deg(rot_y(yaw).T @ Cs))
        C[s] = rot_y(yaw)  # только курс
        report.append({"segment": s, "frames": int(sizes[s]), "connected": connected, "yaw_deg": round(yaw, 2), "tilt_deg": round(tilt, 2)})
    return np.array(C), report


# ---------- совместное уточнение ----------

def bundle_adjust(R_init: np.ndarray, R_prior: np.ndarray, matches: list[PairMatch], ref: int,
                  scales_deg=(4.0, 2.0, 1.0, 0.5), iters: int = 5, sigma_corr_deg: float = 0.3,
                  sigma_grav_deg: float = 2.0, log=print) -> np.ndarray:
    n = len(R_init)
    R = R_init.copy()
    I = np.concatenate([np.full(len(m.a), m.i) for m in matches])
    J = np.concatenate([np.full(len(m.b), m.j) for m in matches])
    A = np.concatenate([m.a for m in matches])
    B = np.concatenate([m.b for m in matches])
    grav = np.einsum("nij,i->nj", R_prior, UP)  # направление «вверх» в системе каждой камеры по ARCore
    w_corr = 1 / np.radians(sigma_corr_deg) ** 2
    w_grav = 1 / np.radians(sigma_grav_deg) ** 2
    S_up = skew(UP)
    R_ref = R_init[ref].copy()

    for scale in scales_deg:
        c = np.radians(scale)
        for _ in range(iters):
            P = np.einsum("nij,nj->ni", R[I], A)
            Q = np.einsum("nij,nj->ni", R[J], B)
            E = P - Q
            e = np.linalg.norm(E, axis=1)
            w = w_corr / (1 + (e / c) ** 2)  # робастные веса Коши

            Hb = np.zeros((n, n, 3, 3))
            g = np.zeros((n, 3))
            Hii = w[:, None, None] * (I3 - P[:, :, None] * P[:, None, :])
            Hjj = w[:, None, None] * (I3 - Q[:, :, None] * Q[:, None, :])
            Hij = w[:, None, None] * (Q[:, :, None] * P[:, None, :] - np.einsum("ni,ni->n", P, Q)[:, None, None] * I3)
            np.add.at(Hb, (I, I), Hii)
            np.add.at(Hb, (J, J), Hjj)
            np.add.at(Hb, (I, J), Hij)
            np.add.at(Hb, (J, I), np.transpose(Hij, (0, 2, 1)))
            np.add.at(g, I, w[:, None] * np.cross(P, E))
            np.add.at(g, J, -w[:, None] * np.cross(Q, E))

            # гравитация: Rᵢᵀ·up должно совпадать с ARCore; якобиан Rᵢᵀ·[up]×
            r_g = np.einsum("nij,i->nj", R, UP) - grav
            Jg = np.einsum("nba,bk->nak", R, S_up)
            idx = np.arange(n)
            Hb[idx, idx] += w_grav * np.einsum("nai,naj->nij", Jg, Jg)
            g += w_grav * np.einsum("nai,na->ni", Jg, r_g)

            # опорный кадр не двигаем (иначе общий поворот сцены не определён)
            Hb[ref, ref] += 1e8 * I3
            dref = R[ref] @ R_ref.T
            g[ref] += 1e8 * 0.5 * np.array([dref[2, 1] - dref[1, 2], dref[0, 2] - dref[2, 0], dref[1, 0] - dref[0, 1]])

            H = Hb.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
            H[np.diag_indices_from(H)] += 1e-6 * H.diagonal().mean() + 1e-9
            delta = np.linalg.solve(H, -g.reshape(-1)).reshape(n, 3)
            R = exp_so3(delta) @ R
        log(f"  масштаб {scale}°: медиана расхождения лучей {np.degrees(np.median(e)):.3f}°")
    return R


def residuals_deg(R: np.ndarray, matches: list[PairMatch]) -> np.ndarray:
    out = []
    for m in matches:
        P = m.a @ R[m.i].T
        Q = m.b @ R[m.j].T
        out.append(np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(P - Q, axis=1) / 2, 0, 1))))
    return np.concatenate(out) if out else np.zeros(0)


# ---------- запуск ----------

def split_unlinked_gaps(frames, seg: np.ndarray, matches, gap_s: float = 3.0, min_pairs: int = 3, log=print) -> np.ndarray:
    """Новый сегмент и после долгой потери отслеживания (пропуск кадров > gap_s), если кадры после пропуска
    не связаны по изображению с кадрами до него (меньше min_pairs пар). ARCore после пропуска может вернуться
    в систему с другим курсом, почти не сдвинувшись по положению, — по скачку положения такой сброс не виден.
    Ночной балкон (2026-12-04_22-30): после 10,5 с без отслеживания кадры 259–271 «повернулись» на ~123°
    и нарисовали окно второй раз. В остальных съёмках через долгие пропуски проходят 5–143 пары — их не режем."""
    seg = seg.copy()
    t = np.array([f.t for f in frames]) / 1000
    idx = np.arange(len(frames))
    for i in np.nonzero(np.diff(t) > gap_s)[0]:
        if seg[i] != seg[i + 1]:
            continue  # уже разрез по скачку положения
        before = (seg == seg[i]) & (idx <= i)
        after = (seg == seg[i]) & (idx > i)
        cross = sum(1 for m in matches if (before[m.i] and after[m.j]) or (before[m.j] and after[m.i]))
        if cross < min_pairs:
            seg[idx > i] += 1
            log(f"  после кадра {frames[i].n} отслеживания не было {t[i + 1] - t[i]:.1f} с, а пар через пропуск {cross} — новый сегмент")
    return seg


def refine_session(session_dir: Path, max_speed: float = 25.0, log=print) -> dict:
    from . import viz

    t0 = time.time()
    session = load_session(session_dir, refined=False)
    frames, _ = select_frames(session.frames, max_speed_deg=max_speed)
    R0 = np.array([f.R for f in frames])
    seg = split_segments(frames)
    log(f"Сессия {session.id}: {len(frames)} кадров, сегментов (сбросов ARCore + 1): {seg.max() + 1}")

    feats = detect_features(frames, log=log)
    pairs = candidate_pairs(frames, seg)
    log(f"  пар-кандидатов: {len(pairs)}")
    matches = match_pairs(feats, pairs, seg, log=log)
    cross = sum(seg[m.i] != seg[m.j] for m in matches)
    log(f"  принято пар: {len(matches)} (из них через сброс: {cross})")

    seg = split_unlinked_gaps(frames, seg, matches, log=log)
    C, seg_report = align_segments(R0, seg, matches)
    for d in align_segments.last_diagnostics:
        log(f"  связь сегментов {d['segments']}: пар {d['pairs']}, без наклона {d.get('after_tilt_filter')}, "
            f"в согласии {d.get('consensus', 0)}{'' if 'yaw_deg' not in d else f', курс {d['yaw_deg']:+.1f}°'}; "
            f"курсы {d['yaws']}, наклоны {d['tilts']}")
    for s in seg_report:
        log(f"  сегмент {s['segment']}: {s['frames']} кадров, поправка курса {s['yaw_deg']:+.1f}°, наклон {s['tilt_deg']:.1f}°{'' if s['connected'] else ' — НЕ СВЯЗАН с остальными'}")
    R_seg = np.einsum("nij,njk->nik", C[seg], R0)

    # Сегменты, не связанные с основным, исключаем: их курс относительно остальных неизвестен.
    seg_ok = np.array([s["connected"] for s in seg_report])
    frame_ok = seg_ok[seg]
    matches = [m for m in matches if frame_ok[m.i] and frame_ok[m.j]]
    ref = int(np.nonzero(seg == np.argmax(np.bincount(seg)))[0][0])
    R = bundle_adjust(R_seg, R0, matches, ref, log=log)

    res0, res1, res2 = residuals_deg(R0, matches), residuals_deg(R_seg, matches), residuals_deg(R, matches)
    pair_count = np.zeros(len(frames), int)
    for m in matches:
        pair_count[m.i] += 1
        pair_count[m.j] += 1
    linked = pair_count > 0
    corr = np.einsum("nij,nkj->nik", R, R0)  # R·R0ᵀ — поправка в системе мира

    # Кадры без совпадений (однотонный потолок, пол) уточнить не по чему. Курс ARCore дрейфует
    # ступеньками, поэтому берём поправку ближайших по времени сопоставленных кадров того же сегмента,
    # если соседи слева и справа согласны (< 5°); иначе кадр исключаем.
    interpolated = []
    for k in np.nonzero(~linked & frame_ok)[0]:
        same = np.nonzero(linked & (seg == seg[k]))[0]
        before, after = same[same < k], same[same > k]
        if len(before) and len(after) and angle_deg(corr[before[-1]].T @ corr[after[0]]) < 5:
            tb, ta, tk = frames[before[-1]].t, frames[after[0]].t, frames[k].t
            a = (tk - tb) / max(ta - tb, 1e-6)
            corr[k] = chordal_mean(np.array([corr[before[-1]], corr[after[0]]]), np.array([1 - a, a]))
        elif len(before) and not len(after) and k - before[-1] <= 3:
            corr[k] = corr[before[-1]]
        elif len(after) and not len(before) and after[0] - k <= 3:
            corr[k] = corr[after[0]]
        else:
            frame_ok[k] = False
            continue
        R[k] = corr[k] @ R0[k]
        interpolated.append(k)
    out = session.out_dir
    data = {
        "session": session.id,
        "method": "SIFT + RANSAC (чистое вращение) + выравнивание сегментов по курсу + робастное уточнение поворотов",
        "rotations": {str(f.n): np.round(R[k], 6).tolist() for k, f in enumerate(frames) if frame_ok[k]},
        "segments": seg_report,
        "frame_segment": {str(f.n): int(seg[k]) for k, f in enumerate(frames)},
        "excluded_frames": [f.n for k, f in enumerate(frames) if not frame_ok[k]],
        "interpolated_frames": [frames[k].n for k in interpolated],
        "frame_pairs": {str(f.n): int(pair_count[k]) for k, f in enumerate(frames)},
        "pair_list": [
            {"a": frames[m.i].n, "b": frames[m.j].n, "inliers": m.n_inliers, "matches": m.n_matches,
             "residual_deg": round(float(np.median(r)), 3)}
            for m, r in ((m, residuals_deg(R, [m])) for m in matches)
        ],
        "pairs": len(matches),
        "pairs_cross_segment": int(cross),
        "residual_deg": {
            name: {"median": round(float(np.median(r)), 3), "p90": round(float(np.percentile(r, 90)), 3)}
            for name, r in [("arcore", res0), ("after_segments", res1), ("refined", res2)]
        },
        "correction_deg": {"median": round(float(np.median(angle_deg(corr))), 2), "max": round(float(angle_deg(corr).max()), 2)},
        "seconds": round(time.time() - t0, 1),
    }
    (out / REFINED_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    viz.save_refine_corrections(out / "refine_corrections.png", frames, corr, seg, linked)
    viz.save_refine_residuals(out / "refine_residuals.png", res0, res1, res2)
    best = max((m for m in matches if seg[m.i] != seg[m.j]), key=lambda m: m.n_inliers, default=None) or max(matches, key=lambda m: m.n_inliers)
    viz.save_matches(out / "refine_matches.jpg", frames[best.i], frames[best.j], best.pts_i, best.pts_j)

    truth = session.dir / "out" / "true_rotations.json"
    if truth.exists():
        data["vs_truth_deg"] = compare_to_truth(truth, frames, R0, R)
        (out / REFINED_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Готово за {data['seconds']} с: расхождение лучей (медиана) ARCore {data['residual_deg']['arcore']['median']}° → "
        f"после сегментов {data['residual_deg']['after_segments']['median']}° → итог {data['residual_deg']['refined']['median']}°")
    log(f"  кадров без совпадений: поправка взята у соседей — {len(interpolated)}, исключено всего — {len(data['excluded_frames'])}")
    return data


def compare_to_truth(truth_file: Path, frames: list[Frame], R0: np.ndarray, R: np.ndarray) -> dict:
    """Для синтетики: ошибка ориентаций до и после уточнения (с точностью до общего поворота сцены)."""
    T = json.loads(truth_file.read_text(encoding="utf-8"))
    Rt = np.array([T[str(f.n)] for f in frames])

    def err(Rx):
        G = chordal_mean(np.einsum("nij,nkj->nik", Rt, Rx))  # общий поворот сцены: Rt_i ≈ G·Rx_i
        e = angle_deg(np.einsum("nji,jk,nkl->nil", Rt, G, Rx))  # угол Rt_iᵀ·G·Rx_i
        return {"median": round(float(np.median(e)), 3), "max": round(float(e.max()), 3)}

    return {"arcore": err(R0), "refined": err(R)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Уточнение поворотов кадров по изображению")
    ap.add_argument("session", type=Path)
    ap.add_argument("--max-speed", type=float, default=25.0)
    args = ap.parse_args(argv)
    refine_session(args.session, args.max_speed)


if __name__ == "__main__":
    main()
