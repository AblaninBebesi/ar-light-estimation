"""Предсказания модели для кадров наших съёмок — для демонстрации на странице предпросмотра (web/preview.html).

Для каждого кадра (каждого второго): свет по одному кадру от модели и оценка ARCore из того же кадра, обе — в виде,
понятном просмотрщику (как lights.json): фон — 9 гармоник, главный источник — направленный свет. Всё переведено
в систему координат и единицы измеренного света этой съёмки:
  - направление: из системы «по курсу камеры» в мир (по уточнённой позе кадра); ARCore — из его сырой системы в уточнённую;
  - яркость модели: из единиц кадра в единицы панорамы (делим на усиление кадра g из этапа 2);
  - ARCore: у него свои единицы — масштабируем, чтобы средняя освещённость граней кубика совпала с измеренной
    (сравниваем только «форму» его света, это указано на странице).

    cd nn
    python -m lightnet.export_demo --run runs/mnv3_soft        # все обработанные съёмки → ../data/sessions/<id>/out/nn_predictions.json
    python -m lightnet.export_demo --run runs/mnv3_soft --sessions 2026-11-28_18-31_komnata
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data as D
from .evaluate import ROOT, angle_deg, angles_from_R, load_model, measured_lighting
from .model import lighting_from_outputs
from pipeline.params import sh_basis, sh_irradiance  # noqa: E402  (путь к cv/ добавлен в evaluate)
from pipeline.session import load_session  # noqa: E402

NN = Path(__file__).resolve().parents[1]
LUMA = np.array([0.2126, 0.7152, 0.0722])

# сетка направлений для поворота гармоник (проекция повёрнутой функции на базис)
_lam, _phi = np.meshgrid((np.arange(64) + 0.5) / 64 * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(32) + 0.5) / 32 * np.pi)
_DIRS = np.stack([np.cos(_phi) * np.sin(_lam), np.sin(_phi), -np.cos(_phi) * np.cos(_lam)], -1).reshape(-1, 3)
_W = ((2 * np.pi / 64) * (np.pi / 32) * np.cos(_phi)).reshape(-1)
_B = sh_basis(_DIRS)


def sh_heading_to_world(sh_h: np.ndarray, heading: float) -> np.ndarray:
    """Гармоники в системе «по курсу камеры» → в мир: f_мир(d) = f_курс(R_y(h)·d)."""
    f = sh_basis(_DIRS @ D.rot_y(heading).T) @ sh_h  # значения в направлениях мира
    return np.einsum("nk,nc,n->kc", _B, f, _W)


def light_entry(direction: np.ndarray, E_rgb: np.ndarray, softness: float = 0.5) -> dict:
    """Направленный свет в формате lights.json (как окно этапа 5)."""
    E = np.maximum(E_rgb, 0)
    Ey = float(E @ LUMA)
    color = (E / max(Ey, 1e-9)).tolist() if Ey > 0 else [1.0, 1.0, 1.0]
    d = direction / (np.linalg.norm(direction) or 1)
    return {"id": 1, "type": "window", "direction": d.round(5).tolist(), "direction_raw": d.round(5).tolist(),
            "intensity": round(Ey, 6), "intensity_rgb": E.round(6).tolist(), "color": [round(c, 5) for c in color],
            "shadow_softness": softness, "elevation_raw_deg": round(float(np.degrees(np.arcsin(np.clip(d[1], -1, 1)))), 1)}


@torch.no_grad()
def export_session(model, device, sid: str, step: int = 2) -> dict:
    sdir = ROOT / "data" / "sessions" / sid
    lights = json.loads((sdir / "out" / "lights.json").read_text(encoding="utf-8"))
    gains = json.loads((sdir / "out" / "radiometry.json").read_text(encoding="utf-8"))["log2_gain"]
    raw = {f.n: f.R for f in load_session(sdir, refined=False).frames}
    frames = [f for f in load_session(sdir).frames if f.refined and str(f.n) in gains and f.light][::step]
    irr_true_fn, main_true = measured_lighting(lights)
    irr_true = irr_true_fn(D.NORMALS)
    out = []
    for s in range(0, len(frames), 64):
        batch = frames[s:s + 64]
        imgs = [cv2.resize(cv2.imread(str(f.path))[:, :, ::-1], (D.CAM_W, D.CAM_H), interpolation=cv2.INTER_AREA) for f in batch]
        angs = np.array([angles_from_R(f.R) for f in batch])
        o = model(torch.from_numpy(np.stack(imgs)).to(device), torch.tensor(angs[:, 1], dtype=torch.float32, device=device),
                  torch.tensor(angs[:, 2], dtype=torch.float32, device=device))
        psh, pd, pE = (t.cpu().numpy() for t in lighting_from_outputs(o))
        for i, f in enumerate(batch):
            h = angs[i, 0]
            g = 2.0 ** np.array(gains[str(f.n)])  # кадр ≈ g · яркость панорамы
            sh_w = sh_heading_to_world(psh[i], h) / g[None, :]
            d_w = D.rot_y(h).T @ pd[i]
            E_w = pE[i] / g
            # ARCore: направление — в уточнённую систему; масштаб — по средней освещённости граней (у него свои единицы)
            d_a = f.R @ raw[f.n].T @ np.array(f.light["direction"], float)
            sh0 = np.array(f.light["sh0"], float)
            I_a = np.array(f.light["intensity"], float)
            irr_a = 0.886227 * sh0[None, :] + np.maximum(D.NORMALS @ d_a, 0)[:, None] * I_a[None, :]
            k = float((irr_true @ LUMA).mean() / max((irr_a @ LUMA).mean(), 1e-9))
            sh_a = np.zeros((9, 3))
            sh_a[0] = sh0 * k
            out.append({
                "n": f.n, "file": f.path.relative_to(sdir).as_posix(), "heading_deg": round(float(np.degrees(h)), 1),
                "pitch_deg": round(float(np.degrees(angs[i, 1])), 1),
                "model": {"sh9_rgb": sh_w.round(6).tolist(), "light": light_entry(d_w, E_w)},
                "arcore": {"sh9_rgb": sh_a.round(6).tolist(), "light": light_entry(d_a, I_a * k, 0.3), "scale": round(k, 5)},
                "dir_err_model_deg": round(angle_deg(d_w, main_true), 1) if main_true is not None else None,
                "dir_err_arcore_deg": round(angle_deg(d_a, main_true), 1) if main_true is not None else None,
            })
    return {"session": sid, "frames": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--sessions", nargs="*", help="какие съёмки (по умолчанию — все обработанные)")
    args = ap.parse_args(argv)
    run = args.run if args.run.is_absolute() else NN / args.run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(run, device)
    # все обработанные съёмки (не только шесть из отчёта) — новые появятся в сравнении сами
    found = sorted(p.parent.parent.name for p in (ROOT / "data" / "sessions").glob("*/out/lights.json")
                   if (p.parent / "radiometry.json").exists() and (p.parent.parent / "session.json").exists())
    for sid in (args.sessions or found):
        sdir = ROOT / "data" / "sessions" / sid
        if not (sdir / "out" / "lights.json").exists():
            continue
        r = export_session(model, device, sid, args.step)
        r.update({"run": run.name, "backbone": ck["backbone"], "epoch": ck["epoch"]})
        (sdir / "out" / "nn_predictions.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        errs = [x["dir_err_model_deg"] for x in r["frames"] if x["dir_err_model_deg"] is not None]
        print(f"{sid}: кадров {len(r['frames'])}, медиана ошибки направления {np.median(errs):.0f}° → out/nn_predictions.json")


if __name__ == "__main__":
    main()
