"""Обучение LightNet на датасете из lightnet/make_dataset.py.

    cd nn
    python -m lightnet.train --epochs 20                       # → runs/<имя>/best.pt, history.csv, curves.png, metrics.json
    python -m lightnet.train --backbone resnet18 --name r18

Метрики проверки (на панорамах, которых модель не видела):
  dir_deg      — медианная ошибка направления главного источника, градусы (только где источник заметен, w ≥ 0,5);
  irr_stops    — средняя ошибка освещённости 6 граней «кубика», ступени (|log₂ предсказ./истина|): как ошиблась бы
                 заливка белой болванки — общая мера и для фона, и для источника;
  те же метрики у «константы» — среднего ответа по обучающей выборке (нижняя планка: модель должна быть лучше).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import LightNet, flip_horizontal, irradiance_on_normals, lighting_from_outputs, loss_fn, targets_from_labels

NN = Path(__file__).resolve().parents[1]
DATA = NN / "data" / "dataset"
LUMA = torch.tensor([0.2126, 0.7152, 0.0722])


def load(split: str, data: str = "dataset") -> dict:
    z = np.load(NN / "data" / data / f"{split}.npz")
    return {k: z[k] for k in z.files}


def to_t(d: dict, idx, device) -> tuple:
    img = torch.from_numpy(d["image"][idx]).to(device, non_blocking=True)
    f = lambda k: torch.from_numpy(d[k][idx]).to(device)  # noqa: E731
    t = targets_from_labels(f("sh"), f("main_dir"), f("main_E"))
    return img, f("pitch"), f("roll"), t, f("w_dir"), (f("sh"), f("main_dir"), f("main_E"))


@torch.no_grad()
def evaluate(model, d: dict, device, batch=256, const: dict | None = None) -> dict:
    """Метрики на выборке; const — средний ответ (для «константы»)."""
    model.eval()
    dir_err, w_all, irr_err, inview = [], [], [], []
    for s in range(0, len(d["image"]), batch):
        idx = np.arange(s, min(s + batch, len(d["image"])))
        img, pitch, roll, t, w, (sh, md, mE) = to_t(d, idx, device)
        if const is None:
            o = model(img, pitch, roll)
        else:
            o = {k: v.to(device).expand(len(idx), -1) for k, v in const.items()}
            o["dir"] = torch.nn.functional.normalize(o["dir"], dim=1)
        psh, pd, pE = lighting_from_outputs(o)
        cos = (pd * md).sum(1).clamp(-1, 1)
        dir_err.append(torch.rad2deg(torch.acos(cos)).cpu())
        # источник в кадре: ближе 30° к оси камеры (в системе «по курсу» ось — (0, sin наклон, −cos наклон))
        fwd = torch.stack([torch.zeros_like(pitch), torch.sin(pitch), -torch.cos(pitch)], 1)
        inview.append(((md * fwd).sum(1) > np.cos(np.radians(30))).cpu())
        w_all.append(w.cpu())
        pi = (irradiance_on_normals(psh, pd, pE) @ LUMA.to(device)).clamp_min(1e-6)
        ti = (irradiance_on_normals(sh, md, mE) @ LUMA.to(device)).clamp_min(1e-6)
        irr_err.append(torch.log2(pi / ti).abs().mean(1).cpu())
    de, w, ie, iv = torch.cat(dir_err), torch.cat(w_all), torch.cat(irr_err), torch.cat(inview)
    sel = w >= 0.5
    med = lambda m: float(de[m].median()) if m.any() else float("nan")  # noqa: E731
    return {"dir_deg": float(de[sel].median()) if sel.any() else float("nan"),
            "dir_deg_in_view": med(sel & iv), "dir_deg_out_of_view": med(sel & ~iv), "share_in_view": float(iv[sel].float().mean()),
            "dir_within_30deg": float((de[sel] < 30).float().mean()) if sel.any() else float("nan"),
            "irr_stops": float(ie.mean()), "irr_stops_median": float(ie.median()), "n": len(ie), "n_dir": int(sel.sum())}


def white_balance_jitter(img_u8: torch.Tensor, t: dict, sigma: float):
    """Камера с другим балансом белого: каналы кадра (в линейных единицах) и цвет света в ответе — на одни
    и те же множители. Тогда модель учится не «свет всегда такого цвета, как в обучающих комнатах», а читать цвет."""
    n = img_u8.shape[0]
    gain = torch.exp(torch.randn(n, 1, 1, 3, device=img_u8.device) * sigma)
    x = img_u8.float() / 255.0
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * gain
    lin = lin.clamp(0, 1)
    enc = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp_min(1e-8) ** (1 / 2.4) - 0.055)
    t = dict(t)
    lg = torch.log(gain.view(n, 3))
    t["log_c00"] = t["log_c00"] + lg
    t["log_E"] = t["log_E"] + lg  # E и добавка фона в log_E масштабируются одинаково
    return enc * 255.0, t


def mean_outputs(d: dict) -> dict:
    t = targets_from_labels(torch.from_numpy(d["sh"]), torch.from_numpy(d["main_dir"]), torch.from_numpy(d["main_E"]))
    return {k: v.mean(0, keepdim=True) for k, v in t.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenet_v3_large")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze", type=int, default=0, help="заморозить первые N блоков основы (меньше запоминания)")
    ap.add_argument("--wb", type=float, default=0.0, help="сдвиг баланса белого: σ лог-усиления каналов (кадр и ответ вместе)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--data", default="dataset", help="папка датасета в data/")
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = NN / "runs" / (args.name or f"{args.backbone}_{time.strftime('%m%d-%H%M')}")
    run.mkdir(parents=True, exist_ok=True)
    print(f"устройство: {device}{' — ' + torch.cuda.get_device_name(0) if device == 'cuda' else ''}; запуск → {run}")

    tr, va = load("train", args.data), load("val", args.data)
    print(f"обучение: {len(tr['image'])} кадров, проверка: {len(va['image'])}")
    model = LightNet(args.backbone).to(device)
    model.head[2].p = args.dropout
    for blk in list(model.features.children())[: args.freeze]:
        for p_ in blk.parameters():
            p_.requires_grad_(False)
    backbone_params = [p_ for p_ in model.features.parameters() if p_.requires_grad]
    print(f"обучаемых параметров: {sum(p_.numel() for p_ in model.parameters() if p_.requires_grad) / 1e6:.2f} млн"
          f" (заморожено блоков основы: {args.freeze}); баланс белого σ = {args.wb}")
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": args.lr * 0.3}, {"params": head_params, "lr": args.lr}], weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr["image"]) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.3, args.lr], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    const = mean_outputs(tr)
    base = evaluate(model, va, device, const=const)
    print(f"константа (средний ответ): направление {base['dir_deg']:.1f}°, освещённость граней {base['irr_stops']:.2f} ступ.")

    hist, best, best_score = [], None, float("inf")
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr["image"]))
        sums, nb = {}, 0
        for s in range(0, len(perm), args.batch):
            idx = np.sort(perm[s:s + args.batch])
            img, pitch, roll, t, w, _ = to_t(tr, idx, device)
            if np.random.rand() < 0.5:
                img, pitch, roll, t = flip_horizontal(img, pitch, roll, t)
            if args.wb > 0:
                img, t = white_balance_jitter(img, t, args.wb)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                o = model(img, pitch, roll)
            o = {k: v.float() for k, v in o.items()}
            loss, parts = loss_fn(o, t, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0) + v
            nb += 1
        m = evaluate(model, va, device)
        row = {"epoch": ep, **{f"train_{k}": v / nb for k, v in sums.items()}, **{f"val_{k}": v for k, v in m.items()}, "seconds": round(time.time() - t0)}
        hist.append(row)
        score = m["irr_stops"] + m["dir_deg"] / 30  # одна ступень освещённости ≈ 30° направления
        if score < best_score:
            best_score, best = score, dict(m, epoch=ep)
            torch.save({"model": model.state_dict(), "backbone": args.backbone, "epoch": ep, "val": m}, run / "best.pt")
        print(f"эпоха {ep:2d}: потери {sum(sums.values()) / nb:.3f} · проверка: направление {m['dir_deg']:.1f}° "
              f"(в кадре {m['dir_deg_in_view']:.0f}°, за кадром {m['dir_deg_out_of_view']:.0f}°), освещённость граней {m['irr_stops']:.2f} ступ. · {row['seconds']} с")

    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        wr.writeheader()
        wr.writerows(hist)
    (run / "metrics.json").write_text(json.dumps({"best_val": best, "constant_val": base, "args": vars(args)}, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [h["epoch"] for h in hist]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].plot(ep, [h["val_dir_deg"] for h in hist], label="модель")
        ax[0].axhline(base["dir_deg"], color="gray", ls="--", label="константа")
        ax[0].set(title="Направление главного источника (проверка)", xlabel="эпоха", ylabel="медианная ошибка, °")
        ax[0].legend()
        ax[1].plot(ep, [h["val_irr_stops"] for h in hist], label="модель")
        ax[1].axhline(base["irr_stops"], color="gray", ls="--", label="константа")
        ax[1].set(title="Освещённость граней кубика (проверка)", xlabel="эпоха", ylabel="средняя ошибка, ступени")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(run / "curves.png", dpi=120)
    except Exception as e:  # графики — не главное
        print(f"графики не построились: {e}")
    print(f"лучшее: эпоха {best['epoch']}, направление {best['dir_deg']:.1f}°, освещённость {best['irr_stops']:.2f} ступ. → {run / 'best.pt'}")


if __name__ == "__main__":
    main()
