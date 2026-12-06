"""Библиотека панорам: место → варианты освещения, без повторной съёмки.

Каталог — data/library.json (поверх data/sessions/<id>/out/ — там уже свет и панорама каждой съёмки):

    {"places": [{"id": "komnata", "name": "Комната", "spot_hint": "...", "reference": "<сессия>",
                 "variants": [{"session": "<id>", "label": "день, солнце", "tags": {"time": "day", ...},
                               "yaw_to_ref_deg": 3.1, "match": 0.82, "margin": 0.3}]}]}

Все варианты одного места совмещены по курсу с опорным (yaw_to_ref_deg: долгота в опорной панораме =
долгота в панораме варианта + δ). Тогда в AR достаточно привязаться к любому варианту — к тому, что похож на
текущее освещение, — и показывать можно любой: ψ_v = ψ_r + δ_r − δ_v (см. web/src/ar/main.js).

Совмещение панорам — тот же приём, что сверка кадра с панорамой на планшете (web/src/ar/exposure.js), но
освещение у вариантов разное (день/вечер, лампы вкл/выкл), поэтому сравниваем не яркость, а края: модуль
градиента log-яркости (косяки, углы, мебель). Яркие места (лампы, окна) и полюса (потолок, пол — по курсу
малоинформативны) исключаем.

    python -m pipeline.library list
    python -m pipeline.library add komnata ../data/sessions/<id> --name "Комната" --label "вечер, люстра" --tags time=evening,lamps=on
    python -m pipeline.library align komnata          # пересчитать δ всех вариантов относительно опорного
    python -m pipeline.library pair <сессия A> <сессия B>   # совместить две панорамы, с картинкой
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .radiometry import luminance

ROOT = Path(__file__).resolve().parents[2] / "data"
LIBRARY = ROOT / "library.json"
W_ALIGN = 512  # 0,7° на столбец; уточняем параболой
LAT_MAX_DEG = 60.0
BRIGHT_STOPS = 2.5  # ярче — источник света: у вариантов разный, в сравнение не берём


# ---------- совмещение двух панорам по курсу ----------

def _features(session_dir: Path, W: int = W_ALIGN) -> dict:
    rgb = np.load(Path(session_dir) / "out" / "radiance.npy").astype(np.float32)
    small = cv2.resize(rgb, (W, W // 2), interpolation=cv2.INTER_AREA)
    Y = luminance(small)
    seen = Y > 0
    med = float(np.median(Y[seen]))
    logY = np.log2(np.maximum(Y, med * 2.0**-8) / med)
    H = W // 2
    lat = 90 - (np.arange(H) + 0.5) * 180 / H
    band = np.abs(lat) <= LAT_MAX_DEG
    # края: модуль градиента log-яркости (по долготе — с учётом шва), слегка размытый
    gx = np.roll(logY, -1, axis=1) - np.roll(logY, 1, axis=1)
    gy = np.zeros_like(logY)
    gy[1:-1] = logY[2:] - logY[:-2]
    grad = cv2.GaussianBlur(np.hypot(gx, gy).astype(np.float32), (0, 0), 1.0)
    valid = seen & band[:, None] & (logY < BRIGHT_STOPS)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # края ярких пятен — тоже их
    return {"grad": grad, "logY": logY - np.where(valid, logY, 0).sum(1, keepdims=True) / np.maximum(valid.sum(1, keepdims=True), 1),
            "valid": valid, "W": W}


def _ncc_curve(fa: np.ndarray, fb: np.ndarray, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
    """NCC(a, сдвиг b на s столбцов вправо) для всех s — по пикселям, видимым в обеих."""
    W = fa.shape[1]
    out = np.zeros(W)
    for s in range(W):
        b = np.roll(fb, s, axis=1)
        m = va & np.roll(vb, s, axis=1)
        if m.sum() < 500:
            out[s] = -1
            continue
        x, y = fa[m], b[m]
        x = x - x.mean()
        y = y - y.mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        out[s] = (x * y).sum() / den if den > 0 else 0
    return out


def align_pair(ref_dir: Path, var_dir: Path) -> dict:
    """δ: долгота в панораме ref = долгота в панораме var + δ. Края дают ответ, яркость — проверку."""
    a, b = _features(ref_dir), _features(var_dir)
    W = a["W"]
    cg = _ncc_curve(a["grad"], b["grad"], a["valid"], b["valid"])
    cl = _ncc_curve(a["logY"], b["logY"], a["valid"], b["valid"])
    curve = cg + 0.5 * cl  # края главнее; яркость помогает, когда освещение похоже
    s = int(np.argmax(curve))
    c0, cm, cp = curve[s], curve[s - 1], curve[(s + 1) % W]
    den = cm - 2 * c0 + cp
    sub = float(np.clip(0.5 * (cm - cp) / den, -0.5, 0.5)) if den < 0 else 0.0
    delta = ((s + sub) * 360 / W + 180) % 360 - 180
    far = np.abs(((np.arange(W) - s) * 360 / W + 180) % 360 - 180) > 20
    return {"delta_deg": round(float(delta), 2), "match_edges": round(float(cg[s]), 3), "match_brightness": round(float(cl[s]), 3),
            "margin": round(float(c0 - curve[far].max()), 3), "curve": curve}


def save_pair_figure(path: Path, ref_dir: Path, var_dir: Path, delta_deg: float, W: int = 1024):
    """Две панорамы друг под другом, вариант повёрнут на δ: косяки и углы должны встать друг под другом."""
    def tm(d):
        rgb = cv2.resize(np.load(Path(d) / "out" / "radiance.npy").astype(np.float32), (W, W // 2), interpolation=cv2.INTER_AREA)
        Y = luminance(rgb)
        img = rgb / (np.percentile(Y[Y > 0], 90) * 1.2)
        return (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[:, :, ::-1]
    a, b = tm(ref_dir), np.roll(tm(var_dir), int(round(delta_deg / 360 * W)), axis=1)
    grid = np.vstack([a, np.full((6, W, 3), 255, np.uint8), b])
    for x in range(0, W, W // 24):
        grid[:, x] = (grid[:, x] * 0.5 + np.array([0, 200, 255]) * 0.5).astype(np.uint8)
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------- каталог ----------

def load_library() -> dict:
    if LIBRARY.exists():
        return json.loads(LIBRARY.read_text(encoding="utf-8"))
    return {"places": []}


def save_library(lib: dict):
    LIBRARY.write_text(json.dumps(lib, ensure_ascii=False, indent=1), encoding="utf-8")


def session_dir(session_id: str) -> Path:
    return ROOT / "sessions" / session_id


def processed(session_id: str) -> bool:
    out = session_dir(session_id) / "out"
    return (out / "lights.json").exists() and (out / "viewer" / "viewer.json").exists() and (out / "radiance.npy").exists()


def _wrap(a):
    return (np.asarray(a) + 180) % 360 - 180


def solve_yaws(n: int, pairs: list[tuple[int, int, float, float]], ref: int = 0, iters: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Согласовать попарные совмещения: x_i — δ варианта i к опорному (lon_ref = lon_i + x_i), пара (a, b, d, w)
    говорит x_b − x_a = d. Взвешенные наименьшие квадраты на окружности, веса Коши (масштаб 5°): одна ошибочная
    пара (два варианта без общих хороших ориентиров) не портит остальных. Возвращает x и невязку каждой пары."""
    x = np.zeros(n)
    # начальное приближение — дерево от опорного по самым уверенным парам
    known = {ref}
    for a, b, d, w in sorted(pairs, key=lambda p: -p[3]) * n:
        if a in known and b not in known:
            x[b] = x[a] + d
            known.add(b)
        elif b in known and a not in known:
            x[a] = x[b] - d
            known.add(a)
    for _ in range(iters):
        A, rhs, W = [], [], []
        for a, b, d, w in pairs:
            r = float(_wrap(x[b] - x[a] - d))
            row = np.zeros(n)
            row[b], row[a] = 1, -1
            A.append(row)
            rhs.append(-r)
            W.append(w / (1 + (r / 5.0) ** 2))
        A, rhs, W = np.array(A), np.array(rhs), np.sqrt(np.array(W))
        keep = [i for i in range(n) if i != ref]
        dx, *_ = np.linalg.lstsq(A[:, keep] * W[:, None], rhs * W, rcond=None)
        x[keep] += dx
    res = np.array([float(_wrap(x[b] - x[a] - d)) for a, b, d, w in pairs])
    return _wrap(x), res


def align_place(place: dict, log=print):
    """δ всех вариантов к опорному: совмещаем все пары и согласуем (см. solve_yaws)."""
    vs = place["variants"]
    if not vs:
        return
    ids = [v["session"] for v in vs]
    ref_id = place.get("reference") if place.get("reference") in ids else ids[0]
    place["reference"] = ref_id
    ref = ids.index(ref_id)
    pairs, info = [], []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            r = align_pair(session_dir(ids[i]), session_dir(ids[j]))  # lon_i = lon_j + d  ⇒  x_j − x_i = d
            w = max(r["margin"], 0.01) * max(r["match_edges"], 0.01)
            pairs.append((i, j, r["delta_deg"], w))
            info.append(r)
    x, res = solve_yaws(len(ids), pairs, ref) if pairs else (np.zeros(1), np.zeros(0))
    for k, v in enumerate(vs):
        mine = [(abs(res[n]), info[n]) for n, (a, b, _, _) in enumerate(pairs) if k in (a, b)]
        good = [m for e, m in mine if e < 8]
        # надёжно — хотя бы одна согласованная пара с явным пиком; у ночного балкона к сумеречному (2026-12-04)
        # общих краёв почти нет (видны только проёмы и фонари): края 0,25, отрыв 0,09 — поворот не доказан
        v["reliable"] = k == ref or any(m["match_edges"] >= 0.3 and m["margin"] >= 0.1 for m in good)
        v["yaw_to_ref_deg"] = round(float(x[k]), 2)
        v["match"] = round(max((m["match_edges"] for m in good), default=0.0), 3) if k != ref else None
        v["consistency_deg"] = round(float(np.median([e for e, _ in mine])), 1) if mine else None
        v.pop("margin", None)
    for n, (a, b, d, w) in enumerate(pairs):
        flag = "" if abs(res[n]) < 8 else "  ← не согласуется с остальными, вес снижен"
        log(f"  {ids[a]} ↔ {ids[b]}: δ = {d:+.1f}°, края {info[n]['match_edges']:.2f}, отрыв {info[n]['margin']:.2f}, невязка {res[n]:+.1f}°{flag}")
    for v in vs:
        log(f"  {v['session']}: δ к опорному {v['yaw_to_ref_deg']:+.1f}° (невязка пар {v['consistency_deg']}°)"
            + ("" if v["reliable"] else " — НЕНАДЁЖНО: мало общих краёв, проверьте картинкой pair"))


def add_variant(place_id: str, session_id: str, name: str | None = None, label: str | None = None,
                tags: dict | None = None, spot_hint: str | None = None, log=print) -> dict:
    place_id = place_id.lower()  # «Balkon» и «balkon» — одно место
    if not processed(session_id):
        raise ValueError(f"сессия {session_id} не обработана (нет out/lights.json, out/viewer/viewer.json или radiance.npy)")
    lib = load_library()
    place = next((p for p in lib["places"] if p["id"] == place_id), None)
    if place is None:
        place = {"id": place_id, "name": name or place_id, "spot_hint": spot_hint or "", "reference": None, "variants": []}
        lib["places"].append(place)
    if name:
        place["name"] = name
    if spot_hint:
        place["spot_hint"] = spot_hint
    v = next((v for v in place["variants"] if v["session"] == session_id), None)
    if v is None:
        v = {"session": session_id}
        place["variants"].append(v)
    v["label"] = label or v.get("label") or session_id
    v["tags"] = {**v.get("tags", {}), **(tags or {})}
    align_place(place, log)
    save_library(lib)
    return place


def _tags(s: str | None) -> dict:
    return dict(kv.split("=", 1) for kv in s.split(",") if "=" in kv) if s else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Библиотека панорам: место → варианты освещения")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p_add = sub.add_parser("add")
    p_add.add_argument("place")
    p_add.add_argument("session", type=Path)
    p_add.add_argument("--name")
    p_add.add_argument("--label")
    p_add.add_argument("--tags", help="time=evening,lamps=on,weather=cloudy")
    p_add.add_argument("--spot", help="как найти точку съёмки")
    p_al = sub.add_parser("align")
    p_al.add_argument("place")
    p_pair = sub.add_parser("pair")
    p_pair.add_argument("a", type=Path)
    p_pair.add_argument("b", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "list":
        for p in load_library()["places"]:
            print(f"{p['id']} — {p['name']} (опорный {p['reference']}; точка: {p.get('spot_hint') or '—'})")
            for v in p["variants"]:
                print(f"   {v['session']}: {v['label']} {v.get('tags', {})} δ = {v.get('yaw_to_ref_deg')}° совпадение {v.get('match')}")
    elif args.cmd == "add":
        place = add_variant(args.place, args.session.name, args.name, args.label, _tags(args.tags), args.spot)
        print(f"{place['id']}: вариантов {len(place['variants'])}, опорный {place['reference']}")
    elif args.cmd == "align":
        lib = load_library()
        place = next(p for p in lib["places"] if p["id"] == args.place)
        align_place(place)
        save_library(lib)
    elif args.cmd == "pair":
        r = align_pair(args.a, args.b)
        print({k: v for k, v in r.items() if k != "curve"})
        fig = args.b / "out" / f"align_to_{args.a.name}.jpg"
        save_pair_figure(fig, args.a, args.b, r["delta_deg"])
        print(f"картинка: {fig}")


if __name__ == "__main__":
    sys.exit(main())
