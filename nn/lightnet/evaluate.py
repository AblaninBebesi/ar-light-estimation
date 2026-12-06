"""Проверка обученной модели: тестовые панорамы и кадры наших настоящих съёмок.

    cd nn
    python -m lightnet.evaluate --run runs/mnv3_e25

1. Тест (30 панорам Poly Haven, которых модель не видела) — те же метрики, что при обучении, и «константа».
2. Настоящие кадры (../data/sessions/<id>): настоящая камера планшета, незнакомые комнаты. Эталон — наш измеренный
   свет (lights.json: лампы, окна, фон). Сравниваем модель и оценку ARCore (записана в каждом кадре):
   - направление главного источника, градусы (ARCore переведён из своей сырой системы в уточнённую, где посчитан
     наш свет);
   - «форма» освещённости 6 граней кубика — без общего масштаба (у ARCore свои единицы): насколько верно, какая
     грань светлее, ступени;
   - у модели ещё и абсолютная ошибка освещённости, ступени (наш свет переведён в единицы кадра его усилением g).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data as D
from .model import LightNet, lighting_from_outputs
from .train import evaluate as eval_split, load, mean_outputs

NN = Path(__file__).resolve().parents[1]
ROOT = NN.parent
sys.path.insert(0, str(ROOT / "cv"))
from pipeline.params import sh_irradiance  # noqa: E402
from pipeline.session import load_session  # noqa: E402

LUMA = np.array([0.2126, 0.7152, 0.0722])
SESSIONS = ["2026-11-28_13-52_komnata", "2026-11-28_17-05_komnata", "2026-11-28_18-09_komnata",
            "2026-11-29_19-17_komnata", "2026-11-27_22-44_komnata", "2026-11-28_18-31_komnata"]


def load_model(run: Path, device):
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    m = LightNet(ck["backbone"], pretrained=False).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def angles_from_R(R: np.ndarray) -> tuple[float, float, float]:
    """Камера → мир: курс (долгота взгляда), наклон, крен — как в lightnet/data.py camera_rotation."""
    f = -R[:, 2]
    return float(np.arctan2(f[0], -f[2])), float(np.arcsin(np.clip(f[1], -1, 1))), float(np.arctan2(R[1, 0], R[1, 1]))


def angle_deg(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1))))


def measured_lighting(lights: dict):
    """Наш измеренный свет в точке съёмки: функция освещённости по нормали + главный источник (направление)."""
    c = np.array(lights["center_xr"])
    sh = np.array(lights["ambient"]["sh9_rgb"])
    srcs, main, best = [], None, -1
    for l in lights["lights"]:
        if l.get("ignored") or not l.get("intensity"):
            continue
        if l.get("position_xr"):
            v = np.array(l["position_xr"]) - c
            d2 = float(v @ v)
            dirv, E = v / np.sqrt(d2), np.array(l["intensity_rgb"]) / d2 if l.get("intensity_rgb") else np.full(3, l["intensity"] / d2)
        else:
            dirv = np.array(l.get("direction_raw") or l["direction"], float)
            dirv /= np.linalg.norm(dirv)
            E = np.array(l["intensity_rgb"]) if l.get("intensity_rgb") else np.full(3, l["intensity"])
        srcs.append((dirv, E))
        Ey = float(E @ LUMA)
        if Ey > best:
            best, main = Ey, dirv

    def irr(normals):
        out = np.maximum(sh_irradiance(sh, normals), 0)
        for dv, E in srcs:
            out = out + np.maximum(normals @ dv, 0)[:, None] * E[None, :]
        return out
    return irr, main


def shape(irr_rgb: np.ndarray) -> np.ndarray:
    y = np.log2(np.maximum(irr_rgb @ LUMA, 1e-9))
    return y - y.mean()


@torch.no_grad()
def eval_session(model, device, sid: str, step: int = 3) -> dict:
    sdir = ROOT / "data" / "sessions" / sid
    lights = json.loads((sdir / "out" / "lights.json").read_text(encoding="utf-8"))
    gains = json.loads((sdir / "out" / "radiometry.json").read_text(encoding="utf-8"))["log2_gain"]
    raw = {f.n: f.R for f in load_session(sdir, refined=False).frames}
    frames = [f for f in load_session(sdir).frames if f.refined and str(f.n) in gains and f.light][::step]
    irr_true_fn, main_true = measured_lighting(lights)
    imgs, angs = [], []
    for f in frames:
        img = cv2.imread(str(f.path))[:, :, ::-1]
        imgs.append(cv2.resize(img, (D.CAM_W, D.CAM_H), interpolation=cv2.INTER_AREA))
        angs.append(angles_from_R(f.R))
    angs = np.array(angs)
    x = torch.from_numpy(np.stack(imgs)).to(device)
    o = model(x, torch.tensor(angs[:, 1], dtype=torch.float32, device=device), torch.tensor(angs[:, 2], dtype=torch.float32, device=device))
    psh, pd, pE = (t.cpu().numpy() for t in lighting_from_outputs(o))
    world_normals = D.NORMALS
    rows = []
    for i, f in enumerate(frames):
        h = angs[i, 0]
        Rh = D.rot_y(h)  # мир → «по курсу камеры»
        d_model = Rh.T @ pd[i]
        g = 2.0 ** np.array(gains[str(f.n)])  # кадр ≈ g · яркость панорамы
        n_h = world_normals @ Rh.T
        irr_model = np.maximum(sh_irradiance(psh[i], n_h), 0) + np.maximum(n_h @ pd[i], 0)[:, None] * pE[i][None, :]
        irr_true = irr_true_fn(world_normals) * g
        # ARCore: направление в сырой системе ARCore → в уточнённую (там посчитан наш свет)
        d_arc = f.R @ raw[f.n].T @ np.array(f.light["direction"], float)
        irr_arc = 0.886227 * np.array(f.light["sh0"])[None, :] + np.maximum(world_normals @ d_arc, 0)[:, None] * np.array(f.light["intensity"])[None, :]
        rows.append({
            "frame": f.n, "pitch_deg": round(float(np.degrees(angs[i, 1])), 1),
            "dir_model_deg": angle_deg(d_model, main_true) if main_true is not None else None,
            "dir_arcore_deg": angle_deg(d_arc, main_true) if main_true is not None else None,
            "shape_model": float(np.abs(shape(irr_model) - shape(irr_true)).mean()),
            "shape_arcore": float(np.abs(shape(irr_arc) - shape(irr_true)).mean()),
            "abs_model": float(np.abs(np.log2(np.maximum(irr_model @ LUMA, 1e-9) / np.maximum(irr_true @ LUMA, 1e-9))).mean()),
            # знак: > 0 — модель светлее измеренного (в среднем по граням)
            "bias_model": float(np.log2(np.maximum(irr_model @ LUMA, 1e-9) / np.maximum(irr_true @ LUMA, 1e-9)).mean()),
        })
    med = lambda k: float(np.median([r[k] for r in rows if r[k] is not None])) if rows else None  # noqa: E731
    return {"session": sid, "frames": len(rows), "dir_model_deg": med("dir_model_deg"), "dir_arcore_deg": med("dir_arcore_deg"),
            "shape_model": med("shape_model"), "shape_arcore": med("shape_arcore"), "abs_model": med("abs_model"),
            "bias_model": med("bias_model"), "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", default=None, help="датасет для теста (по умолчанию — тот, на котором училась модель)")
    args = ap.parse_args(argv)
    run = args.run if args.run.is_absolute() else NN / args.run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(run, device)
    print(f"модель: {ck['backbone']}, эпоха {ck['epoch']}")

    data = args.data or json.loads((run / "metrics.json").read_text(encoding="utf-8"))["args"].get("data", "dataset")
    te, tr = load("test", data), load("train", data)
    print(f"датасет: {data}")
    m_test = eval_split(model, te, device)
    m_const = eval_split(model, te, device, const=mean_outputs(tr))
    print(f"ТЕСТ (30 незнакомых панорам, {m_test['n']} кадров): направление {m_test['dir_deg']:.1f}° "
          f"(в пределах 30° — {100 * m_test['dir_within_30deg']:.0f} %), освещённость граней {m_test['irr_stops']:.2f} ступ.")
    print(f"     константа: направление {m_const['dir_deg']:.1f}°, освещённость {m_const['irr_stops']:.2f} ступ.")

    real = []
    for sid in SESSIONS:
        if not (ROOT / "data" / "sessions" / sid / "out" / "lights.json").exists():
            continue
        r = eval_session(model, device, sid)
        real.append(r)
        print(f"{sid}: кадров {r['frames']} · направление: модель {r['dir_model_deg']:.0f}°, ARCore {r['dir_arcore_deg']:.0f}° · "
              f"форма освещённости: модель {r['shape_model']:.2f}, ARCore {r['shape_arcore']:.2f} ступ. · абсолютная (модель) {r['abs_model']:.2f} ступ., сдвиг {r['bias_model']:+.2f}")
    allrows = [x for r in real for x in r["rows"]]
    summary = {k: float(np.median([x[k] for x in allrows if x[k] is not None])) for k in ("dir_model_deg", "dir_arcore_deg", "shape_model", "shape_arcore", "abs_model", "bias_model")}
    print(f"ВСЕ настоящие кадры ({len(allrows)}): направление — модель {summary['dir_model_deg']:.0f}°, ARCore {summary['dir_arcore_deg']:.0f}°; "
          f"форма — модель {summary['shape_model']:.2f}, ARCore {summary['shape_arcore']:.2f} ступ.; абсолютная (модель) {summary['abs_model']:.2f} ступ., сдвиг {summary['bias_model']:+.2f}")
    out = {"test": m_test, "test_constant": m_const, "real_summary": summary,
           "real_sessions": [{k: v for k, v in r.items() if k != "rows"} for r in real]}
    (run / "evaluation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (run / "evaluation_frames.json").write_text(json.dumps({r["session"]: r["rows"] for r in real}, ensure_ascii=False), encoding="utf-8")
    print(f"→ {run / 'evaluation.json'}")


if __name__ == "__main__":
    main()
