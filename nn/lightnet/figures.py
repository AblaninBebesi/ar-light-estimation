"""Картинки для презентации: nn/figures/tr/*.png (по-турецки, для слайдов) и nn/figures/ru/*.png (по-русски).

    cd nn
    python -m lightnet.figures                    # обе версии, все картинки
    python -m lightnet.figures --lang tr --only 3 4

Цвета: модель — синий, ARCore — оранжевый, третья серия — бирюзовый (палитра проверена на различимость, в т. ч.
при нарушениях цветового зрения); «константа» — серый. Значения подписаны прямо на графиках.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import data as D  # noqa: E402
from .evaluate import load_model  # noqa: E402
from .model import lighting_from_outputs  # noqa: E402
from .train import load  # noqa: E402

NN = Path(__file__).resolve().parents[1]
ROOT = NN.parent
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, GRAYBAR = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
RUN_MAIN = NN / "runs" / "mnv3_soft"  # итоговая модель (мягкая тоновая кривая)
RUN_FIRST = NN / "runs" / "mnv3_e25"  # первая модель (жёсткая обрезка) — на ней видно переобучение
REAL = ["2026-11-28_13-52_komnata", "2026-11-28_17-05_komnata", "2026-11-28_18-09_komnata", "2026-11-29_19-17_komnata",
        "2026-11-27_22-44_komnata", "2026-11-28_18-31_komnata"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

# ---------- подписи ----------
S = {
    "ru": {
        "f1_title": "HDR-панорама комнаты (Poly Haven «{name}», CC0) и четыре «камеры планшета» на ней",
        "f1_crop": "{k}: кадр 192×120, экспозиция ×{e:.2f}",
        "f2_sup": "Переобучение: на знакомых комнатах ошибка падает почти до нуля, на новых — стоит с 5-й эпохи",
        "dir_title": "Ошибка направления на главный источник", "irr_title": "Ошибка освещённости граней кубика",
        "epoch": "эпоха", "deg": "градусы", "stops_x2": "ступени (1 ступень = ×2)",
        "train_rooms": "обучающие комнаты (по функции потерь)", "val_rooms": "новые комнаты (проверка, медиана)",
        "val_rooms2": "новые комнаты (проверка)", "const": "константа", "memorize": "модель запоминает\n242 комнаты",
        "f3_title": "30 незнакомых комнат: модель «видит» источник, если он в кадре",
        "g_all": "все кадры", "g_in": "источник в кадре", "g_out": "источник за кадром", "share": "({p:.0f} % кадров)",
        "const_mean": "константа (средний ответ)", "model": "модель", "med_dir": "медианная ошибка направления, °",
        "f4_sup": "Настоящая камера планшета, наши съёмки (эталон — измеренный свет). Модель училась только на имитации",
        "dir_short": "Направление на главный источник", "shape_title": "«Форма» света: какая грань кубика светлее",
        "med_err_deg": "медианная ошибка, °", "med_err_stops": "медианная ошибка, ступени",
        "our_model": "наша модель (1 кадр)", "arcore": "ARCore (тот же кадр)",
        "sessions": ["комната,\nдень", "комната,\nпасмурно", "комната,\nвечер +\nсумерки", "комната,\nвечер,\nлюстра",
                     "комната,\nночь,\nлампа", "балкон,\nсумерки"], "all_frames": "все\n{n} кадров",
        "f5_sup": "Имитация → реальность: камера планшета сжимает света, а не обрезает — научили этому имитатор",
        "clip_title": "Сколько кадра выбито в белое", "clip_x": "доля пересвеченных пикселей в кадре, %",
        "clip_y": "доля кадров, % (накопленная)", "sim_hard": "имитация: жёсткая обрезка", "sim_soft": "имитация: мягкое «плечо»",
        "real_tab": "настоящий планшет", "worst10": "в худших 10 %: ≥{v:.0f} %",
        "bias_title": "Сдвиг яркости на настоящих кадрах", "bias_y": "ступени (−1 = вдвое темнее)",
        "hard": "жёсткая обрезка", "soft": "мягкое «плечо»",
        "good": "Удачные", "bad": "Неудачные", "err": "ошибка {e:.0f}°", "inview": " · источник в кадре",
        "note1": "стрелки — вид сверху: куда светит главный источник (вверх — куда смотрит камера)",
        "note2": "бирюзовая — правда (из панорамы), синяя — модель по одному кадру",
        "look": "взгляд", "elev": "высота: правда {t:+.0f}°, модель {p:+.0f}°",
    },
    "tr": {
        "f1_title": "Odanın HDR panoraması (Poly Haven “{name}”, CC0) ve üzerinde dört “tablet kamerası”",
        "f1_crop": "{k}: kare 192×120, pozlama ×{e:.2f}",
        "f2_sup": "Aşırı öğrenme: bilinen odalarda hata neredeyse sıfıra iniyor, yeni odalarda 5. epoktan sonra değişmiyor",
        "dir_title": "Ana ışık kaynağının yön hatası", "irr_title": "Küp yüzlerinin aydınlanma hatası",
        "epoch": "epok", "deg": "derece", "stops_x2": "stop (1 stop = 2 kat)",
        "train_rooms": "eğitim odaları (kayıp fonksiyonundan)", "val_rooms": "yeni odalar (doğrulama, medyan)",
        "val_rooms2": "yeni odalar (doğrulama)", "const": "sabit tahmin", "memorize": "model 242 odayı\nezberliyor",
        "f3_title": "30 yeni oda: kaynak kadrajdaysa model onu “görüyor”",
        "g_all": "tüm kareler", "g_in": "kaynak kadrajda", "g_out": "kaynak kadraj dışında", "share": "(karelerin %{p:.0f}'i)",
        "const_mean": "sabit tahmin (ortalama cevap)", "model": "model", "med_dir": "medyan yön hatası, °",
        "f4_sup": "Tabletin gerçek kamerası, kendi çekimlerimiz (referans: ölçülen ışık). Model yalnızca simülasyonla eğitildi",
        "dir_short": "Ana ışık kaynağının yönü", "shape_title": "Işığın “şekli”: küpün hangi yüzü daha aydınlık",
        "med_err_deg": "medyan hata, °", "med_err_stops": "medyan hata, stop",
        "our_model": "bizim model (1 kare)", "arcore": "ARCore (aynı kare)",
        "sessions": ["oda,\ngündüz", "oda,\nkapalı hava", "oda,\nakşam +\nalacakaranlık", "oda,\nakşam,\navize",
                     "oda,\ngece,\nlamba", "balkon,\nalacakaranlık"], "all_frames": "tümü\n{n} kare",
        "f5_sup": "Simülasyon → gerçeklik: tablet kamerası parlak alanları kesmiyor, sıkıştırıyor; simülatöre bunu öğrettik",
        "clip_title": "Karenin ne kadarı beyaza patlamış", "clip_x": "patlamış piksellerin oranı, %",
        "clip_y": "karelerin oranı, % (birikimli)", "sim_hard": "simülasyon: sert kesme", "sim_soft": "simülasyon: yumuşak “omuz”",
        "real_tab": "gerçek tablet", "worst10": "en kötü %10: ≥%{v:.0f}",
        "bias_title": "Gerçek karelerde parlaklık kayması", "bias_y": "stop (−1 = iki kat daha karanlık)",
        "hard": "sert kesme", "soft": "yumuşak “omuz”",
        "good": "Başarılı", "bad": "Başarısız", "err": "hata {e:.0f}°", "inview": " · kaynak kadrajda",
        "note1": "oklar üstten görünüm: ana kaynağın yönü (yukarı = kameranın baktığı yön)",
        "note2": "turkuaz: gerçek değer (panoramadan), mavi: tek kareden model tahmini",
        "look": "bakış", "elev": "yükseklik: gerçek {t:+.0f}°, model {p:+.0f}°",
    },
}


def tonemap(rgb: np.ndarray) -> np.ndarray:
    Y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    x = rgb / (np.percentile(Y[Y > 0], 90) * 1.3 + 1e-9)
    return np.clip(D.srgb_encode(x), 0, 1)


def bar_labels(ax, bars, fmt="{:.0f}", suffix="", size=10):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h) + suffix, (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, color=INK)


# ---------- 1. как делаются примеры ----------

def fig_dataset(L, out):
    name = "entrance_hall"
    rgb = cv2.imread(str(NN / "data" / "polyhaven" / "2k" / f"{name}_2k.hdr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float32)
    pano = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(3)
    views = [(-2.4, 0.15), (-0.9, -0.25), (0.6, 0.35), (2.1, 0.0)]
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    fig = plt.figure(figsize=(12, 6.6))
    fig.text(0.01, 0.985, L["f1_title"].format(name=name), fontsize=13, fontweight="bold", va="top")
    ax = fig.add_axes([0.13, 0.41, 0.74, 0.53])
    ax.imshow(tonemap(pano))
    ax.set_axis_off()
    f = (D.CAM_W / 2) / np.tan(np.radians(D.HFOV_DEG) / 2)
    edge = np.array([(x, 0) for x in np.linspace(0, D.CAM_W, 40)] + [(D.CAM_W, y) for y in np.linspace(0, D.CAM_H, 25)]
                    + [(x, D.CAM_H) for x in np.linspace(D.CAM_W, 0, 40)] + [(0, y) for y in np.linspace(D.CAM_H, 0, 25)])
    rays = np.stack([(edge[:, 0] - D.CAM_W / 2) / f, -(edge[:, 1] - D.CAM_H / 2) / f, -np.ones(len(edge))], 1)
    for k, ((h, p), c) in enumerate(zip(views, colors)):
        d = rays @ D.camera_rotation(h, p, 0.0).T
        lon = np.arctan2(d[:, 0], -d[:, 2])
        lat = np.arcsin(d[:, 1] / np.linalg.norm(d, axis=1))
        x = (lon + np.pi) / (2 * np.pi) * 1024
        y = (np.pi / 2 - lat) / np.pi * 512
        for seg in np.split(np.arange(len(x)), np.nonzero(np.abs(np.diff(x)) > 500)[0] + 1):
            ax.plot(x[seg], y[seg], color=c, lw=2)
        ax.text(x.mean(), y.min() - 6, str(k + 1), color="white", fontsize=12, fontweight="bold", ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc=c, ec="none"))
        img, e = D.simulate_camera(D.render_crop(pano, h, p, 0.0), rng)
        a2 = fig.add_axes([0.01 + k * 0.248, 0.02, 0.235, 0.33])
        a2.imshow(img)
        a2.set_xticks([])
        a2.set_yticks([])
        for s in a2.spines.values():
            s.set_visible(True)
            s.set_edgecolor(c)
            s.set_linewidth(3)
        a2.set_title(L["f1_crop"].format(k=k + 1, e=e), fontsize=10, fontweight="normal", loc="left")
    fig.savefig(out / "01_dataset.png")
    plt.close(fig)


# ---------- 2. переобучение ----------

def fig_training(L, out):
    rows = list(csv.DictReader(open(RUN_FIRST / "history.csv", encoding="utf-8")))
    m = json.loads((RUN_FIRST / "metrics.json").read_text(encoding="utf-8"))
    ep = [int(r["epoch"]) for r in rows]
    # потери направления — среднее (1 − cos) по обучающим кадрам; «типичный угол» ≈ arccos(1 − потери)
    tr_deg = [np.degrees(np.arccos(1 - float(r["train_dir"]))) for r in rows]
    va_deg = [float(r["val_dir_deg"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].plot(ep, tr_deg, color=ORANGE, lw=2, marker="o", ms=4, label=L["train_rooms"])
    ax[0].plot(ep, va_deg, color=BLUE, lw=2, marker="o", ms=4, label=L["val_rooms"])
    c0 = m["constant_val"]["dir_deg"]
    ax[0].axhline(c0, color=INK2, ls="--", lw=1.5)
    ax[0].text(ep[-1], c0 + 1.5, L["const"], color=INK2, ha="right", va="bottom", fontsize=10)
    ax[0].set(title=L["dir_title"], xlabel=L["epoch"], ylabel=L["deg"], ylim=(0, 85))
    ax[0].legend(loc="lower left", fontsize=10)
    ax[0].annotate(L["memorize"], (ep[-1], tr_deg[-1]), xytext=(ep[-1] - 8, 30), color=INK, fontsize=10,
                   arrowprops=dict(arrowstyle="->", color=INK2))
    ax[1].plot(ep, [float(r["val_irr_stops"]) for r in rows], color=BLUE, lw=2, marker="o", ms=4, label=L["val_rooms2"])
    c1 = m["constant_val"]["irr_stops"]
    ax[1].axhline(c1, color=INK2, ls="--", lw=1.5)
    ax[1].text(ep[-1], c1 + 0.03, L["const"], color=INK2, ha="right", va="bottom", fontsize=10)
    ax[1].set(title=L["irr_title"], xlabel=L["epoch"], ylabel=L["stops_x2"], ylim=(0, 2.2))
    ax[1].legend(loc="lower left", fontsize=10)
    fig.suptitle(L["f2_sup"], x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "02_training.png")
    plt.close(fig)


# ---------- 3. источник в кадре / за кадром (тест) ----------

@torch.no_grad()
def test_errors(run: Path, data: str) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(run, device)
    te, tr = load("test", data), load("train", data)
    preds = []
    for s in range(0, len(te["image"]), 256):
        sl = slice(s, s + 256)
        o = model(torch.from_numpy(te["image"][sl]).to(device), torch.from_numpy(te["pitch"][sl]).to(device),
                  torch.from_numpy(te["roll"][sl]).to(device))
        preds.append(lighting_from_outputs(o)[1].cpu().numpy())
    pd = np.concatenate(preds)
    md = te["main_dir"]
    fwd = np.stack([np.zeros_like(te["pitch"]), np.sin(te["pitch"]), -np.cos(te["pitch"])], 1)
    cdir = tr["main_dir"].mean(0)
    cdir /= np.linalg.norm(cdir)
    return {"err": np.degrees(np.arccos(np.clip((pd * md).sum(1), -1, 1))), "cerr": np.degrees(np.arccos(np.clip(md @ cdir, -1, 1))),
            "inview": (md * fwd).sum(1) > np.cos(np.radians(30)), "w": te["w_dir"], "pred": pd, "te": te}


def fig_inview(L, out, T):
    sel = T["w"] >= 0.5
    groups = [("g_all", sel), ("g_in", sel & T["inview"]), ("g_out", sel & ~T["inview"])]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - 0.19, [np.median(T["cerr"][m]) for _, m in groups], 0.36, color=GRAYBAR, label=L["const_mean"])
    b2 = ax.bar(x + 0.19, [np.median(T["err"][m]) for _, m in groups], 0.36, color=BLUE, label=L["model"])
    bar_labels(ax, b1, suffix="°")
    bar_labels(ax, b2, suffix="°")
    ax.set_xticks(x, [f"{L[k]}\n" + L["share"].format(p=100 * m.sum() / sel.sum()) for k, m in groups])
    ax.set(ylabel=L["med_dir"], ylim=(0, 104))
    ax.set_title(L["f3_title"], pad=12)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out / "03_in_view.png")
    plt.close(fig)


# ---------- 4. настоящие кадры: модель против ARCore ----------

def fig_real(L, out):
    ev = json.loads((RUN_MAIN / "evaluation.json").read_text(encoding="utf-8"))
    by = {s["session"]: s for s in ev["real_sessions"]}
    sess = [by[s] for s in REAL if s in by]
    n_all = sum(s["frames"] for s in sess)
    labels = [L["sessions"][REAL.index(s["session"])] for s in sess] + [L["all_frames"].format(n=n_all)]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    for a, (km, ka, title, unit, fmt, every) in zip(ax, [
            ("dir_model_deg", "dir_arcore_deg", L["dir_short"], L["med_err_deg"], "{:.0f}", True),
            ("shape_model", "shape_arcore", L["shape_title"], L["med_err_stops"], "{:.2f}", False)]):
        vm = [s[km] for s in sess] + [ev["real_summary"][km]]
        va = [s[ka] for s in sess] + [ev["real_summary"][ka]]
        x = np.arange(len(vm)).astype(float)
        x[-1] += 0.5  # «все» — чуть в стороне
        b1 = a.bar(x - 0.2, vm, 0.38, color=BLUE, label=L["our_model"])
        b2 = a.bar(x + 0.2, va, 0.38, color=ORANGE, label=L["arcore"])
        # подписи: на направлении — все (целые, не теснятся), на «форме» — только итог «все» (выборочно)
        bar_labels(a, b1 if every else b1[-1:], fmt, size=9.5)
        bar_labels(a, b2 if every else b2[-1:], fmt, size=9.5)
        a.set_xticks(x, labels, fontsize=9)
        a.set(title=title, ylabel=unit)
        a.set_ylim(0, max(vm + va) * 1.25)
        a.legend(loc="upper left", ncol=2)
    fig.suptitle(L["f4_sup"], x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "04_real_vs_arcore.png")
    plt.close(fig)


# ---------- 5. имитация → реальность ----------

_CLIP = None


def clip_stats():
    global _CLIP
    if _CLIP is None:
        frac = lambda imgs: np.array([(im.max(2) >= 250).mean() for im in imgs])  # noqa: E731
        real = [cv2.resize(cv2.imread(str(f))[:, :, ::-1], (D.CAM_W, D.CAM_H), interpolation=cv2.INTER_AREA)
                for sid in REAL for f in sorted((ROOT / "data" / "sessions" / sid / "frames").glob("*.jpg"))[::6]]
        _CLIP = (frac(load("val", "dataset")["image"][::3]), frac(load("val", "dataset_soft")["image"][::3]), frac(real))
    return _CLIP


def fig_sim2real(L, out):
    hard, soft, real = clip_stats()
    b0 = json.loads((RUN_FIRST / "evaluation.json").read_text(encoding="utf-8"))["real_summary"]["bias_model"]
    b1 = json.loads((RUN_MAIN / "evaluation.json").read_text(encoding="utf-8"))["real_summary"]["bias_model"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for vals, c, lab in [(hard, ORANGE, L["sim_hard"]), (soft, BLUE, L["sim_soft"]), (real, AQUA, L["real_tab"])]:
        v = np.sort(vals * 100)
        ax[0].plot(v, np.linspace(0, 100, len(v)), color=c, lw=2.2, label=f"{lab} ({L['worst10'].format(v=np.percentile(vals, 90) * 100)})")
    ax[0].set(xlim=(0, 30), ylim=(0, 100), xlabel=L["clip_x"], ylabel=L["clip_y"], title=L["clip_title"])
    ax[0].legend(loc="lower right", fontsize=9.5)
    bars = ax[1].bar([0, 1], [b0, b1], 0.55, color=[ORANGE, BLUE])
    for r in bars:
        h = r.get_height()
        ax[1].annotate(f"{h:+.2f}", (r.get_x() + r.get_width() / 2, h), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=11)
    ax[1].axhline(0, color=INK2, lw=1)
    ax[1].set_xticks([0, 1], [L["hard"], L["soft"]])
    ax[1].set(ylim=(-1.5, 0.3), ylabel=L["bias_y"], title=L["bias_title"])
    fig.suptitle(L["f5_sup"], x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "05_sim_to_real.png")
    plt.close(fig)


# ---------- 6. примеры ----------

def compass(ax, true_d, pred_d, L):
    """Вид сверху: куда светит главный источник относительно взгляда камеры (вверх — вперёд)."""
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=INK2, lw=1))
    ax.plot([0, 0], [0.75, 1.0], color=INK2, lw=1.5)
    ax.text(0, 1.06, L["look"], ha="center", va="bottom", fontsize=8, color=INK2)
    for d, c in [(true_d, AQUA), (pred_d, BLUE)]:
        x, y = d[0], -d[2]  # вид сверху: −z — вперёд
        r = np.hypot(x, y) + 1e-9
        ax.annotate("", (x / r * 0.95, y / r * 0.95), (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.4))


def elevation(d):
    return float(np.degrees(np.arcsin(np.clip(d[1], -1, 1))))


def fig_examples(L, out, T):
    te, sel = T["te"], np.nonzero(T["w"] >= 0.5)[0]
    order = sel[np.argsort(T["err"][sel])]
    q = len(order) // 4

    def pick(cands, n):
        """По одному кадру на комнату, равномерно по списку — типичные из этой четверти, а не самые-самые."""
        seen, res = set(), []
        for i in cands[np.linspace(0, len(cands) - 1, max(4 * n, 1)).astype(int)]:
            if te["pano"][i] not in seen and len(res) < n:
                seen.add(te["pano"][i])
                res.append(i)
        return res
    best = order[:q]
    good = pick(best[T["inview"][best]], 2) + pick(best[~T["inview"][best]], 2)
    bad = pick(order[::-1][:q], 4)
    W_IN, H_IN = 13, 6.4
    fig = plt.figure(figsize=(W_IN, H_IN))
    fig.text(0.99, 0.99, L["note1"], ha="right", va="top", fontsize=10, color=INK2)
    fig.text(0.99, 0.955, L["note2"], ha="right", va="top", fontsize=10, color=INK2)
    img_w = 0.15
    img_h = img_w * W_IN * (D.CAM_H / D.CAM_W) / H_IN  # рамка ровно под кадр — без пустых полей
    for row, (idxs, head) in enumerate([(good, L["good"]), (bad, L["bad"])]):
        y0 = 0.60 - row * 0.47
        fig.text(0.01, y0 + img_h + 0.11, head, fontsize=13, fontweight="bold", va="bottom")
        for c, i in enumerate(idxs):
            ax = fig.add_axes([0.01 + c * 0.248, y0, img_w, img_h])
            ax.imshow(te["image"][i])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(L["err"].format(e=T["err"][i]) + (L["inview"] if T["inview"][i] else ""), fontsize=10, loc="left",
                         fontweight="normal")
            ax.set_xlabel(L["elev"].format(t=elevation(te["main_dir"][i]), p=elevation(T["pred"][i])), fontsize=9, color=INK2,
                          loc="left")
            a2 = fig.add_axes([0.163 + c * 0.248, y0 - 0.02, 0.075, img_h + 0.06])
            compass(a2, te["main_dir"][i], T["pred"][i], L)
    fig.savefig(out / "06_examples.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int)
    ap.add_argument("--lang", nargs="*", default=["tr", "ru"], choices=["tr", "ru"])
    args = ap.parse_args(argv)
    want = set(args.only or range(1, 7))
    T = test_errors(RUN_MAIN, "dataset_soft") if want & {3, 6} else None
    for lang in args.lang:
        L, out = S[lang], NN / "figures" / lang
        out.mkdir(parents=True, exist_ok=True)
        if 1 in want:
            fig_dataset(L, out)
        if 2 in want:
            fig_training(L, out)
        if 3 in want:
            fig_inview(L, out, T)
        if 4 in want:
            fig_real(L, out)
        if 5 in want:
            fig_sim2real(L, out)
        if 6 in want:
            fig_examples(L, out, T)
        print(f"{lang}: готово → {out}")


if __name__ == "__main__":
    main()
