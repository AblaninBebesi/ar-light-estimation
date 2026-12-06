"""Скачать HDR-панорамы с Poly Haven (лицензия CC0) для обучения модели оценки освещения.

Только стандартная библиотека Python. Повторный запуск докачивает недостающее и проверяет контрольные суммы (MD5),
уже скачанное не трогает. Рядом пишется manifest.json — метаданные каждой панорамы (категории, теги, автор,
динамический диапазон, баланс белого): пригодятся для разбиения на обучение/проверку и для отчёта.

    cd nn
    python scripts/download_polyhaven.py --dry-run                 # сколько файлов и сколько места, ничего не качая
    python scripts/download_polyhaven.py --res 2k                  # все интерьеры в 2k → data/polyhaven/2k/
    python scripts/download_polyhaven.py --res 2k --limit 5        # первые 5 — для пробы
    python scripts/download_polyhaven.py --categories indoor studio

API: https://api.polyhaven.com (список ассетов — /assets, файлы ассета — /files/<id>).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.polyhaven.com"
UA = {"User-Agent": "webar-light-course-project/0.1"}  # общее имя клиента, без личных данных
ROOT = Path(__file__).resolve().parents[1] / "data" / "polyhaven"


def get_json(url: str, tries: int = 4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as e:
            if k == tries - 1:
                raise
            print(f"  повтор через {2 ** k} с: {e}")
            time.sleep(2**k)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, size: int, digest: str | None, tries: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size != size or (digest and md5(tmp) != digest):
                raise IOError("размер или MD5 не совпали")
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, IOError) as e:
            if k == tries - 1:
                tmp.unlink(missing_ok=True)
                raise
            print(f"  повтор через {2 ** k} с: {e}")
            time.sleep(2**k)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="HDR-панорамы Poly Haven (CC0) для датасета")
    ap.add_argument("--categories", nargs="+", default=["indoor"], help="категории HDRI (indoor, studio, urban, …)")
    ap.add_argument("--res", default="2k", choices=["1k", "2k", "4k", "8k"])
    ap.add_argument("--limit", type=int, default=0, help="не больше N панорам (0 — все)")
    ap.add_argument("--dry-run", action="store_true", help="только посчитать файлы и объём")
    ap.add_argument("--delay", type=float, default=0.3, help="пауза между запросами, с (вежливость к серверу)")
    args = ap.parse_args(argv)

    assets: dict[str, dict] = {}
    for cat in args.categories:
        found = get_json(f"{API}/assets?t=hdris&categories={cat}")
        print(f"категория {cat}: {len(found)} панорам")
        assets.update(found)
    ids = sorted(assets)
    if args.limit:
        ids = ids[: args.limit]

    out = ROOT / args.res
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    plan, total = [], 0
    for n, aid in enumerate(ids, 1):
        files = get_json(f"{API}/files/{aid}")
        f = files.get("hdri", {}).get(args.res, {}).get("hdr")
        if not f:
            print(f"  {aid}: нет {args.res} .hdr — пропуск")
            continue
        dest = out / f"{aid}_{args.res}.hdr"
        have = dest.exists() and dest.stat().st_size == f["size"]
        plan.append((aid, f, dest, have))
        total += 0 if have else f["size"]
        a = assets[aid]
        manifest[aid] = {
            "name": a.get("name"), "categories": a.get("categories"), "tags": a.get("tags"),
            "authors": list((a.get("authors") or {}).keys()), "license": "CC0 1.0",
            "page": f"https://polyhaven.com/a/{aid}", "evs_cap": a.get("evs_cap"),
            "whitebalance": a.get("whitebalance"), "date_taken": a.get("date_taken"),
            "files": {**manifest.get(aid, {}).get("files", {}), args.res: {"file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                                                                           "size": f["size"], "md5": f.get("md5"), "url": f["url"]}},
        }
        if n % 25 == 0:
            print(f"  метаданные: {n}/{len(ids)}")
        time.sleep(args.delay)

    todo = [p for p in plan if not p[3]]
    print(f"\n{args.res}: панорам {len(plan)}, уже есть {len(plan) - len(todo)}, скачать {len(todo)} — {total / 1e9:.2f} ГБ → {out}")
    if args.dry_run:
        return 0
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    t0, done = time.time(), 0
    for k, (aid, f, dest, _) in enumerate(todo, 1):
        try:
            download(f["url"], dest, f["size"], f.get("md5"))
            done += f["size"]
            rate = done / max(time.time() - t0, 1e-3)
            left = (total - done) / max(rate, 1)
            print(f"[{k}/{len(todo)}] {dest.name} {f['size'] / 1e6:.1f} МБ · {rate / 1e6:.1f} МБ/с · осталось ~{left / 60:.0f} мин")
        except Exception as e:  # одна неудача не останавливает остальное — повторный запуск докачает
            print(f"[{k}/{len(todo)}] {aid}: не скачалось ({e})")
        time.sleep(args.delay)
    print(f"готово: {done / 1e9:.2f} ГБ за {(time.time() - t0) / 60:.1f} мин; метаданные — {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
