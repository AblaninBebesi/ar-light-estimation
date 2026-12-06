"""Собрать датасет: из каждой панорамы — N «кадров планшета» и ответы (см. lightnet/data.py).

Разбиение — по панорамам, а не по кадрам: в проверку и тест попадают комнаты, которых модель при обучении
не видела совсем (иначе она «узнаёт» комнату по соседнему кадру, и цифры врут).

    cd nn
    python -m lightnet.make_dataset --per-pano 48         # → data/dataset/{train,val,test}.npz + panoramas.json
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from . import data as D

NN = Path(__file__).resolve().parents[1]
SRC = NN / "data" / "polyhaven" / "2k"
OUT = NN / "data" / "dataset"


def _one(job):
    path, n, seed, tone = job
    rgb = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if rgb is None:
        return path.stem, None
    return path.stem, D.make_examples(rgb[:, :, ::-1], n, np.random.default_rng(seed), tone)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pano", type=int, default=48)
    ap.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tone", default="soft", choices=["soft", "clip"], help="тоновая кривая камеры (см. data.simulate_camera)")
    ap.add_argument("--out", default="dataset", help="папка в data/")
    args = ap.parse_args(argv)
    out_dir = NN / "data" / args.out

    files = sorted(SRC.glob("*.hdr"))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(files))
    n_tr = int(round(args.split[0] * len(files)))
    n_va = int(round(args.split[1] * len(files)))
    split_of = {}
    for rank, i in enumerate(order):
        split_of[files[i].stem] = "train" if rank < n_tr else "val" if rank < n_tr + n_va else "test"

    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(f, args.per_pano, args.seed * 100003 + i, args.tone) for i, f in enumerate(files)]
    t0 = time.time()
    parts = {"train": [], "val": [], "test": []}
    panos = {}
    with Pool(args.workers) as pool:
        for k, (name, ex) in enumerate(pool.imap_unordered(_one, jobs), 1):
            if ex is None:
                print(f"  {name}: не читается — пропуск")
                continue
            s = split_of[name]
            ex["pano"] = np.array([name] * len(ex["image"]))
            parts[s].append(ex)
            panos[name] = {"split": s, "main_dir": ex["pano_main_dir"].round(4).tolist(),
                           "main_E_rgb": ex["pano_main_E"].round(4).tolist(), "main_size_deg": round(float(ex["pano_main_size_deg"]), 1),
                           "w_dir": round(float(ex["w_dir"][0]), 3)}
            if k % 25 == 0:
                print(f"  {k}/{len(jobs)} панорам · {time.time() - t0:.0f} с")
    keys = ["image", "sh", "main_dir", "main_E", "w_dir", "pitch", "roll", "heading", "exposure", "pano"]
    for s, lst in parts.items():
        arrs = {k: np.concatenate([e[k] for e in lst]) for k in keys}
        np.savez(out_dir / f"{s}.npz", **arrs)
        print(f"{s}: панорам {len(lst)}, кадров {len(arrs['image'])}")
    (out_dir / "panoramas.json").write_text(json.dumps({"per_pano": args.per_pano, "seed": args.seed, "tone": args.tone, "panoramas": panos},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"готово за {time.time() - t0:.0f} с → {out_dir}")


if __name__ == "__main__":
    main()
