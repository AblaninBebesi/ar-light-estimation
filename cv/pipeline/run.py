"""Весь конвейер для одной сессии: этапы 1–5 и экспорт для AR-просмотра (этап 6).

    python -m pipeline.run ../data/sessions/<id> [--ceiling-height 2.7] [--width 1024] [--with-panorama]

Печатает строки «STAGE i/n: …» и «DONE …» — по ним dev-сервер показывает ход обработки на планшете.
Для скорости HDR-панорама — 1024×512 (для поиска ламп и света хватает).

Экспорт в out/viewer/:
  env.hdr, full.hdr  — фон без ламп и полная HDR-панорама, сдвинутые на четверть оборота под соглашение
                       three.js (u = atan2(z, x)/2π + ½; у нас долгота считается от −z, см. geometry.py);
  radiance_256.bin   — панорама 256×128 (float32 RGB) для подстройки экспозиции на планшете;
  viewer.json        — что где лежит.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np


def arcore_yaw_offset(session_dir: Path, last: int = 10) -> dict | None:
    """Курс ARCore к концу съёмки относительно панорамы: ψ, при котором долгота в панораме = долгота в мире ARCore + ψ.

    Панорама собрана по уточнённым поворотам (pipeline.refine), а AR-просмотр начинается в текущей системе ARCore,
    которая за съёмку «уплыла» по курсу. Для последних кадров известны оба поворота кадра — сырой (ARCore) и
    уточнённый, их разница вокруг вертикали и есть начальная поправка для просмотра (дальше её отслеживает
    сверка кадра камеры с панорамой на планшете).
    """
    from .session import load_session

    raw = {f.n: f.R for f in load_session(session_dir, refined=False).frames}
    ref = [f for f in load_session(session_dir).frames if f.refined and f.n in raw][-last:]
    if not ref:
        return None
    ang = []
    for f in ref:
        Q = f.R @ raw[f.n].T  # мир ARCore → мир панорамы
        theta = np.arctan2(Q[0, 2] - Q[2, 0], Q[0, 0] + Q[2, 2])  # поворот вокруг y (как Object3D.rotation.y)
        ang.append(-theta)  # поворот на θ сдвигает долготу на −θ
    mean = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
    spread = float(np.degrees(np.max(np.abs(np.angle(np.exp(1j * (np.array(ang) - mean)))))))
    # где стоял снимающий к концу съёмки — в текущей системе ARCore (при скачках внутри съёмки она не совпадает
    # с центром основного куска, в системе которого посчитан свет)
    live = np.median([f.position for f in ref], axis=0)
    return {"deg": round(float(np.degrees(mean)), 2), "spread_deg": round(spread, 2), "frames": [f.n for f in ref],
            "center_live_xr": [round(float(x), 4) for x in live]}


def export_viewer(session_dir: Path) -> dict:
    out = session_dir / "out"
    vdir = out / "viewer"
    vdir.mkdir(exist_ok=True)

    def three_equirect(img: np.ndarray) -> np.ndarray:
        return np.roll(img, -img.shape[1] // 4, axis=1)

    rgb = np.load(out / "radiance.npy").astype(np.float32)
    env = cv2.imread(str(out / "env_no_lights.hdr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float32)
    full = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(vdir / "env.hdr"), np.ascontiguousarray(three_equirect(env)[:, :, ::-1]))
    cv2.imwrite(str(vdir / "full.hdr"), np.ascontiguousarray(three_equirect(full)[:, :, ::-1]))
    small = cv2.resize(rgb, (256, 128), interpolation=cv2.INTER_AREA).astype("<f4")
    (vdir / "radiance_256.bin").write_bytes(small.tobytes())  # наше соглашение (без сдвига)
    meta = {"radiance_small": {"file": "radiance_256.bin", "width": 256, "height": 128, "layout": "float32 RGB, строка 0 — верх; наше equirect"},
            "env_map": "env.hdr", "full_map": "full.hdr", "lights": "../lights.json",
            "arcore_yaw_offset": arcore_yaw_offset(session_dir)}
    (vdir / "viewer.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def main(argv=None):
    from . import detect, locate, params, radiometry
    from .refine import refine_session

    ap = argparse.ArgumentParser(description="Этапы 1–5 и экспорт для AR-просмотра")
    ap.add_argument("session", type=Path)
    ap.add_argument("--ceiling-height", type=float, default=2.7)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--with-panorama", action="store_true", help="заодно собрать обычную панораму этапа 1 (для отчёта)")
    args = ap.parse_args(argv)
    s = str(args.session)

    stages = [("Уточнение поворотов кадров", lambda: refine_session(args.session))]
    if args.with_panorama:
        from . import panorama
        stages.append(("Панорама", lambda: panorama.main([s])))
    stages += [
        ("Выравнивание яркости, HDR", lambda: radiometry.main([s, "--width", str(args.width)])),
        ("Поиск ламп", lambda: detect.main([s])),
        ("Положение ламп", lambda: locate.main([s, "--ceiling-height", str(args.ceiling_height)])),
        ("Цвет и сила света, фон", lambda: params.main([s])),
        ("Подготовка для AR", lambda: export_viewer(args.session)),
    ]
    t_all = time.time()
    for i, (name, fn) in enumerate(stages, 1):
        print(f"STAGE {i}/{len(stages)}: {name}", flush=True)
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # сообщаем серверу и выходим с ошибкой
            print(f"ERROR {name}: {e}", flush=True)
            traceback.print_exc()
            sys.exit(1)
        print(f"DONE {name}: {time.time() - t0:.1f} с", flush=True)
    print(f"ALL DONE {time.time() - t_all:.1f} с", flush=True)


if __name__ == "__main__":
    main()
