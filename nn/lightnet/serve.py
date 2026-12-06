"""Модель на видеокарте ноутбука для AR-режима «Нейросеть» (web/ar.html): планшет присылает кадр, получает свет.

Процесс запускает dev-сервер (web/dev-server/plugins.js, nnApi) и держит его, пока работает: модель загружается
один раз, дальше ответ — миллисекунды. Протокол — по строке JSON на запрос и ответ (stdin → stdout):

  запрос:  {"id": 7, "w": 192, "h": 120, "img": "<base64 RGB, строки сверху вниз>", "heading": …, "pitch": …, "roll": …}
           (курс, наклон и крен камеры — радианы, из позы ARCore, как в lightnet/data.py camera_rotation)
  ответ:   {"id": 7, "sh9": [[r,g,b]×9], "dir": [x,y,z], "E": [r,g,b], "ms": 12.3}
           — фон (9 гармоник) и главный направленный источник уже в мире ARCore, яркость — в единицах кадра
           (кадр ≈ sRGB(e·L)): рендер с экспозицией 1 совпадёт с камерой.

    cd nn
    python -m lightnet.serve --run runs/mnv3_soft
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data as D
from .evaluate import load_model
from .export_demo import sh_heading_to_world
from .model import lighting_from_outputs

NN = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/mnv3_soft"))
    args = ap.parse_args(argv)
    run = args.run if args.run.is_absolute() else NN / args.run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(run, device)
    with torch.no_grad():  # прогрев: первый проход на видеокарте долгий
        model(torch.zeros(1, D.CAM_H, D.CAM_W, 3, dtype=torch.uint8, device=device), torch.zeros(1, device=device), torch.zeros(1, device=device))
    out = sys.stdout
    out.write(json.dumps({"ready": True, "run": run.name, "backbone": ck["backbone"], "epoch": ck["epoch"], "device": device}) + "\n")
    out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        t0 = time.perf_counter()
        try:
            req = json.loads(line)
            img = np.frombuffer(base64.b64decode(req["img"]), np.uint8).reshape(req["h"], req["w"], 3).copy()
            if (req["w"], req["h"]) != (D.CAM_W, D.CAM_H):
                img = cv2.resize(img, (D.CAM_W, D.CAM_H), interpolation=cv2.INTER_AREA)
            with torch.no_grad():
                o = model(torch.from_numpy(np.ascontiguousarray(img))[None].to(device),
                          torch.tensor([req["pitch"]], dtype=torch.float32, device=device),
                          torch.tensor([req["roll"]], dtype=torch.float32, device=device))
                sh, d, E = (t[0].cpu().numpy().astype(np.float64) for t in lighting_from_outputs(o))
            h = float(req["heading"])
            res = {"id": req.get("id"), "sh9": sh_heading_to_world(sh, h).round(6).tolist(),
                   "dir": (D.rot_y(h).T @ d).round(5).tolist(), "E": E.round(6).tolist(),
                   "ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as e:  # один плохой запрос не должен ронять процесс
            res = {"id": None, "error": str(e)}
            try:
                res["id"] = json.loads(line).get("id")
            except Exception:
                pass
        out.write(json.dumps(res) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
