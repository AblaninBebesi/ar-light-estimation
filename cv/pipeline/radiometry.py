"""Этап 2: выравнивание экспозиций кадров и слияние в панораму с расширенным диапазоном (HDR).

Камера WebXR работает с автоэкспозицией и автобалансом белого, и они меняются от кадра к кадру:
на панораме видны швы, а лампы пересвечены. Модель (в линейных единицах):

    s_i(d) = g_i · L(d),    g_i — неизвестное усиление кадра i (отдельно по R, G, B), L — яркость сцены.

1. Линеаризация: обратная sRGB-гамма. Это приближение — настоящая кривая камеры другая (этап 0: удвоение
   выдержки даёт ×2,8–3,1 в sRGB-линейных единицах). Для поиска ламп важно только, что преобразование монотонное;
   для честной интенсивности позже нужна калибровка отклика (вариант Б). Параметр --response-power частично это учитывает.
2. Усиления: в перекрытии пары кадров r_ij = median(log₂ s_j − log₂ s_i) по непересвеченным и не тёмным пикселям,
   затем МНК  min Σ w_ij (a_j − a_i − r_ij)²,  a = log₂ g, при условии mean(a) = 0; веса уточняются робастно (IRLS).
3. Слияние: L(d) = Σ w·s_i(d)/g_i / Σ w, вес — «шляпа» (0 у пересвеченных и чёрных пикселей) × вес центра кадра;
   второй проход снижает вес наблюдений, отличающихся от первого прохода (люди, параллакс).
4. Где лампа пересвечена во всех или в большинстве кадров, известна только нижняя граница L_c ≥ s_clip / g_c
   (немногие «надёжные» наблюдения ядра лампы — обычно сдвинутый параллаксом тёмный патрон) — маска clipped.

Запуск (из папки cv):  python -m pipeline.radiometry ../data/sessions/<id> [--width 2048]
Результат: out/radiance.npy (float32, H×W×3, линейные единицы), out/radiance.hdr, out/clipped.png и картинки.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .panorama import iter_frame_samples
from .session import Frame, load_session, select_frames

LO, HI = 0.03, 0.92  # sRGB-границы «надёжных» значений для оценки усилений
CLIP = 0.96  # sRGB-значение, начиная с которого считаем пиксель пересвеченным
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def srgb_to_linear(x: np.ndarray, power: float = 1.0) -> np.ndarray:
    x = np.clip(x, 0, 1)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return lin ** (1 / power) if power != 1.0 else lin


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ LUMA


# ---------- 1. усиления кадров ----------

@dataclass
class GainResult:
    log2_gain: np.ndarray  # N×3, mean = 0 по каждому каналу
    connected: np.ndarray  # N, у кадра были пары с перекрытием
    pairs: list[dict]  # i, j, r (3), pixels, residual_before, residual_after


def estimate_gains(frames: list[Frame], W: int = 512, max_angle_deg: float = 55.0, min_pixels: int = 150,
                   power: float = 1.0, log=print) -> GainResult:
    """Усиление каждого кадра по перекрытиям с другими кадрами (на панораме низкого разрешения)."""
    samples = list(iter_frame_samples(frames, W))
    n = len(frames)
    fwd = np.array([f.forward for f in frames])
    cos_lim = np.cos(np.radians(max_angle_deg))
    pairs = []
    for i in range(n):
        si = samples[i]
        for j in range(i + 1, n):
            if fwd[i] @ fwd[j] < cos_lim:
                continue
            sj = samples[j]
            _, ia, ib = np.intersect1d(si.idx, sj.idx, assume_unique=True, return_indices=True)
            if len(ia) < min_pixels:
                continue
            a, b = si.rgb[ia], sj.rgb[ib]
            ok = (a.min(1) > LO) & (a.max(1) < HI) & (b.min(1) > LO) & (b.max(1) < HI)
            if ok.sum() < min_pixels:
                continue
            la, lb = srgb_to_linear(a[ok], power), srgb_to_linear(b[ok], power)
            r = np.median(np.log2(lb) - np.log2(la), axis=0)
            pairs.append({"i": i, "j": j, "r": r, "pixels": int(ok.sum())})
    log(f"  пар кадров с перекрытием: {len(pairs)}")

    P = len(pairs)
    A = np.zeros((P, n))
    r = np.zeros((P, 3))
    for k, p in enumerate(pairs):
        A[k, p["j"]] = 1
        A[k, p["i"]] = -1
        r[k] = p["r"]
    w0 = np.sqrt(np.array([p["pixels"] for p in pairs], float))
    connected = np.zeros(n, bool)
    for p in pairs:
        connected[p["i"]] = connected[p["j"]] = True

    w_rob = np.ones(P)
    a = np.zeros((n, 3))
    for _ in range(6):  # IRLS: пары, не согласные с остальными (движение, параллакс), теряют вес
        Wd = w0 * w_rob
        M = A.T @ (Wd[:, None] * A)
        M += 1e3 * np.ones((n, n)) / n  # условие mean(a) = 0
        M[np.diag_indices(n)] += 1e-6  # кадры без пар остаются на 0
        a = np.linalg.solve(M, A.T @ (Wd[:, None] * r))
        res = luminance((A @ a - r).astype(np.float32))
        w_rob = 1 / (1 + (np.abs(res) / 0.15) ** 2)
    a -= a[connected].mean(axis=0)
    res_after = luminance((A @ a - r).astype(np.float32))
    for k, p in enumerate(pairs):
        p["residual_before"] = float(luminance(r[k].astype(np.float32)))
        p["residual_after"] = float(res_after[k])
        p["r"] = [round(float(x), 4) for x in p["r"]]
    return GainResult(a.astype(np.float32), connected, pairs)


# ---------- 2. слияние ----------

@dataclass
class Radiance:
    rgb: np.ndarray  # H×W×3, линейные единицы (относительно среднего кадра)
    weight: np.ndarray  # H×W
    clipped: np.ndarray  # H×W bool: пересвечено во всех или в большинстве кадров — известна только нижняя граница
    observed: np.ndarray  # H×W bool: пиксель видел хотя бы один кадр
    lower_bound: np.ndarray | None = None  # H×W: наибольшая нижняя граница яркости (Y) по всем кадрам, где пиксель пересвечен.
    # Нужна поиску ламп: если камера смещалась, близкую лампу из-за параллакса в данном направлении видит
    # пересвеченной меньшинство кадров, и слияние её «смывает», а здесь она остаётся.


def hat_weight(srgb: np.ndarray) -> np.ndarray:
    """Доверие к значению: 0 у тёмных и пересвеченных, 1 в середине диапазона."""
    v_max, v_min = srgb.max(axis=1), srgb.min(axis=1)
    return np.clip((CLIP - v_max) / 0.12, 0, 1) * np.clip((v_min - 0.01) / 0.05, 0, 1)


def anchored_frames(session, frames: list[Frame], min_pairs: int = 2) -> np.ndarray | None:
    """Кадры, поворот которых подтверждён изображениями (см. merge_radiance, lb_frame_ok); None — уточнения не было."""
    ref_file = session.out_dir / "refined_rotations.json"
    if not session.data.get("_refined") or not ref_file.exists():
        return None
    rr = json.loads(ref_file.read_text(encoding="utf-8"))
    pairs = rr.get("frame_pairs", {})
    interp = set(rr.get("interpolated_frames", []))
    return np.array([f.n not in interp and pairs.get(str(f.n), 0) >= min_pairs for f in frames])


def merge_radiance(frames: list[Frame], log2_gain: np.ndarray, W: int = 2048, power: float = 1.0,
                   robust_stops: float = 0.4, lb_frame_ok: np.ndarray | None = None, log=print) -> Radiance:
    """lb_frame_ok — кадры, поворот которых подтверждён изображениями (pipeline.refine: ≥ 2 сопоставленных пар,
    не интерполированные); None — все кадры считаются подтверждёнными.
    Нижняя граница — максимум по кадрам: одного кадра с неверным поворотом хватает, чтобы пересвеченная лампочка
    из него легла не на своё место. Слияние такие кадры отсеивает как выбросы, а гладкий потолок вокруг совпадает
    при любом повороте. В сессии 2026-11-28_18-09 кадры 117–121 смотрели вверх на гладкий потолок, ARCore там
    «плыл», и их лампочка дала двух «призраков» в 12° от настоящих ламп. Но и настоящую лампу бывает видно
    пересвеченной только в неподтверждённых кадрах (там же, лампа #4, кадры 255–257). Поэтому неподтверждённые
    кадры могут поднимать границу лишь там, где подтверждённые и так видят яркое (> 2,5 ступени над медианой):
    уточнить яркость лампы — да, создать лампу на тусклом потолке — нет."""
    H = W // 2
    gains = (2.0 ** log2_gain).astype(np.float32)
    clip_lin = float(srgb_to_linear(np.array(CLIP), power))

    def accumulate(ref: np.ndarray | None):
        acc = np.zeros((H * W, 3), np.float32)
        wsum = np.zeros(H * W, np.float32)
        hat_sum = np.zeros(H * W, np.float32)  # сколько «надёжных» наблюдений (без учёта положения в кадре)
        fb_acc = np.zeros((H * W, 3), np.float32)  # запасная оценка по всем наблюдениям — для пересвеченных мест
        fb_w = np.zeros(H * W, np.float32)
        lower = np.zeros((H * W, 3), np.float32)  # нижняя граница по каналам из пересвеченных наблюдений
        lower_u = np.zeros((H * W, 3), np.float32)  # то же от кадров с неподтверждённым поворотом
        sat_w = np.zeros(H * W, np.float32)  # вес наблюдений, где пиксель пересвечен
        seen = np.zeros(H * W, bool)
        for k, s in enumerate(iter_frame_samples(frames, W)):
            est = srgb_to_linear(s.rgb, power) / gains[k]
            hat = hat_weight(s.rgb)
            w = hat * s.weight
            if ref is not None:
                dev = np.abs(np.log2(luminance(est) + 1e-6) - np.log2(luminance(ref[s.idx]) + 1e-6))
                w *= 1 / (1 + (dev / robust_stops) ** 2)
            acc[s.idx] += est * w[:, None]
            wsum[s.idx] += w
            hat_sum[s.idx] += hat
            fb_acc[s.idx] += est * s.weight[:, None]
            fb_w[s.idx] += s.weight
            # канал c пересвечен в кадре k ⇒ L_c ≥ clip_lin / g_c
            bound = np.where(s.rgb >= CLIP, clip_lin / gains[k], 0).astype(np.float32)
            tgt = lower if lb_frame_ok is None or lb_frame_ok[k] else lower_u
            tgt[s.idx] = np.maximum(tgt[s.idx], bound)
            sat_w[s.idx] += s.weight * (s.rgb.max(axis=1) >= CLIP)
            seen[s.idx] = True
        return acc, wsum, hat_sum, fb_acc, fb_w, lower, lower_u, sat_w, seen

    acc, wsum, *_ = accumulate(None)
    first = np.where(wsum[:, None] > 0, acc / np.maximum(wsum, 1e-8)[:, None], 0)
    log("  первый проход слияния готов, второй — с отсевом выбросов")
    acc, wsum, hat_sum, fb_acc, fb_w, lower, lower_u, sat_w, seen = accumulate(first)
    reliable = hat_sum > 0.05
    mostly_sat = sat_w > 0.5 * np.maximum(fb_w, 1e-8)

    def finish(lower):
        rgb = np.where(reliable[:, None], acc / np.maximum(wsum, 1e-8)[:, None], 0)
        # Надёжных наблюдений нет (пересвечено или темно во всех кадрах): запасная оценка, поднятая до нижней границы.
        fallback = np.maximum(fb_acc / np.maximum(fb_w, 1e-8)[:, None], lower)
        rgb = np.where(reliable[:, None], rgb, fallback)
        # Большинство кадров видели место пересвеченным (ядро лампы): немногие «надёжные» наблюдения там —
        # обычно сдвинутый параллаксом тёмный патрон. Доверяем нижней границе.
        return np.where(mostly_sat[:, None], np.maximum(rgb, lower), rgb)

    rgb = finish(lower)
    if lower_u.any():
        Yb = luminance(rgb)
        med = float(np.median(Yb[seen & (Yb > 0)]))
        bright = Yb > med * 2.0 ** 2.5
        lower = np.where(bright[:, None], np.maximum(lower, lower_u), lower)
        rgb = finish(lower)
    clipped = seen & (~reliable | mostly_sat) & (lower.max(axis=1) > 0)
    return Radiance(rgb.reshape(H, W, 3).astype(np.float32), wsum.reshape(H, W), clipped.reshape(H, W), seen.reshape(H, W),
                    luminance(lower).reshape(H, W).astype(np.float32))


def tonemap(rgb: np.ndarray, exposure: float) -> np.ndarray:
    return linear_to_srgb(rgb * exposure)


def auto_exposure(rgb: np.ndarray, observed: np.ndarray, target: float = 0.18) -> float:
    """Экспозиция для показа: медиана яркости → средне-серый."""
    med = float(np.median(luminance(rgb[observed])))
    return target / max(med, 1e-6)


def dynamic_range_stats(rad: Radiance) -> dict:
    Y = luminance(rad.rgb[rad.observed])
    Y = Y[Y > 0]
    if not len(Y):
        return {}
    p = np.percentile(Y, [1, 50, 99, 99.9])
    return {
        "luminance_p1_p50_p99_p999": [float(f"{x:.4g}") for x in p],
        "max_over_median_stops": round(float(np.log2(Y.max() / p[1])), 2),
        "p99_9_over_p1_stops": round(float(np.log2(p[3] / p[0])), 2),
        "clipped_percent_of_sphere": round(float(100 * rad.clipped.mean()), 3),
    }


def main(argv=None):
    from . import viz

    ap = argparse.ArgumentParser(description="Этап 2: выравнивание экспозиций и HDR-слияние")
    ap.add_argument("session", type=Path)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--max-speed", type=float, default=25.0)
    ap.add_argument("--response-power", type=float, default=1.0,
                    help="поправка кривой камеры: lin = sRGB⁻¹(v)^(1/k); 1 — чистая sRGB (по этапу 0 для планшета k≈1.5)")
    ap.add_argument("--arcore", action="store_true", help="позы ARCore вместо уточнённых")
    args = ap.parse_args(argv)

    t0 = time.time()
    session = load_session(args.session, refined=not args.arcore)
    frames, _ = select_frames(session.frames, max_speed_deg=args.max_speed)
    if session.data.get("_refined"):
        frames = [f for f in frames if f.refined]
    print(f"Сессия {session.id}: {len(frames)} кадров{' (уточнённые повороты)' if session.data.get('_refined') else ''}")

    gains = estimate_gains(frames, power=args.response_power)
    keep = gains.connected
    if (~keep).any():
        print(f"  кадров без перекрытий (исключены): {(~keep).sum()}")
    frames_k = [f for f, ok in zip(frames, keep) if ok]
    a = gains.log2_gain[keep]
    span = luminance(a.astype(np.float32))
    print(f"  усиление кадров: от {span.min():+.2f} до {span.max():+.2f} ступеней (размах {span.max() - span.min():.2f})")
    res_b = np.array([abs(p["residual_before"]) for p in gains.pairs])
    res_a = np.array([abs(p["residual_after"]) for p in gains.pairs])
    print(f"  рассогласование пар: до {np.median(res_b):.3f} → после {np.median(res_a):.3f} ступени (медиана)")

    lb_ok = anchored_frames(session, frames_k)
    if lb_ok is not None and (~lb_ok).any():
        print(f"  нижнюю границу не дают {(~lb_ok).sum()} кадров с неподтверждённым поворотом (интерполированы или < 2 пар)")
    rad = merge_radiance(frames_k, a, args.width, power=args.response_power, lb_frame_ok=lb_ok)
    out = session.out_dir
    np.save(out / "radiance.npy", rad.rgb)
    cv2.imwrite(str(out / "radiance.hdr"), rad.rgb[:, :, ::-1].astype(np.float32))
    cv2.imwrite(str(out / "clipped.png"), (rad.clipped * 255).astype(np.uint8))
    np.save(out / "lower_bound.npy", rad.lower_bound.astype(np.float16))
    exposure = auto_exposure(rad.rgb, rad.observed)
    viz.save_rgb(out / "panorama_aligned.jpg", tonemap(rad.rgb, exposure))
    viz.save_gains(out / "gains.png", frames_k, a)
    viz.save_luminance_map(out / "luminance_log.png", rad)
    viz.save_bright_exposures(out / "bright_exposures.jpg", rad, exposure)

    stats = {
        "session": session.id,
        "frames": len(frames_k),
        "frames_without_overlap": int((~keep).sum()),
        "pairs": len(gains.pairs),
        "response_power": args.response_power,
        "gain_stops": {"min": round(float(span.min()), 3), "max": round(float(span.max()), 3)},
        "pair_mismatch_stops_median": {"before": round(float(np.median(res_b)), 4), "after": round(float(np.median(res_a)), 4)},
        "display_exposure": round(exposure, 4),
        **dynamic_range_stats(rad),
        "log2_gain": {str(f.n): [round(float(x), 4) for x in a[k]] for k, f in enumerate(frames_k)},
        "seconds": round(time.time() - t0, 1),
    }
    truth = session.dir / "out" / "true_gains.json"
    if truth.exists():
        T = json.loads(truth.read_text(encoding="utf-8"))
        t = np.array([T[str(f.n)] for f in frames_k])
        est = luminance(a.astype(np.float32))
        err = (est - est.mean()) - (t - t.mean())
        stats["vs_truth_stops"] = {"rmse": round(float(np.sqrt(np.mean(err**2))), 4), "max": round(float(np.abs(err).max()), 4)}
        print(f"  сравнение с истинными усилениями: {stats['vs_truth_stops']}")
    (out / "radiometry.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Готово за {stats['seconds']} с → {out}")
    print(f"  динамический диапазон (p99.9 / p1): {stats.get('p99_9_over_p1_stops')} ступеней; "
          f"пересвечено (в большинстве кадров — известна только нижняя граница): {stats.get('clipped_percent_of_sphere')} % сферы")


if __name__ == "__main__":
    main()
