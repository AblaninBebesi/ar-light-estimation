"""Türkçe rapor için şekiller (docs/figures/tr/): panorama, SIFT eşleşmeleri, kare kazançları,
HDR parlaklık haritası, bulunan kaynaklar ve parametreleri, fon ışığı (9 SH).

Запуск из cv/:  python report_figures_tr.py
Данные — уже обработанные сессии в data/sessions/<id>/out/ (этапы 1–5 должны быть посчитаны).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pipeline.geometry import dirs_from_angles, dirs_to_equirect, equirect_angles  # noqa: E402
from pipeline.params import estimate_params, sh_irradiance  # noqa: E402
from pipeline.radiometry import luminance, tonemap  # noqa: E402
from pipeline.session import load_session  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data" / "sessions"
OUT = ROOT / "docs" / "figures" / "tr"

SALON = "2026-11-27_21-20_Gostinaya"  # первая съёмка: сбросы ARCore, двоения
DAY = "2026-11-28_13-52_komnata"  # день, окна
EVENING = "2026-11-28_18-09_komnata"  # вечер, лампы и окна

INK, QUIET, GRID = "#1f1f1f", "#5f5f5f", "#d9d9d9"
LAMP, WINDOW, WEAK = "#f5a623", "#4ea1ff", "#bdbdbd"  # лампа / окно / слабый (оставлен в фоне)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                     "xtick.color": QUIET, "ytick.color": QUIET, "axes.spines.top": False, "axes.spines.right": False})


def tr_num(x: float, digits: int = 2) -> str:
    """Число с запятой, как принято в турецком: 15.62 → '15,6'."""
    s = f"{x:.{digits}g}" if abs(x) < 10 ** digits else f"{x:.0f}"
    return s.replace(".", ",")


def lat_lines(ax, W: int, H: int, color: str = "white") -> None:
    for lat, label in [(40, "40°"), (0, "ufuk"), (-40, "−40°")]:
        y = (90 - lat) / 180 * H
        ax.axhline(y, color=color, lw=0.6, alpha=0.6)
        ax.text(6, y - 6, label, color=color, fontsize=9)


def fig_panorama() -> None:
    out = SESSIONS / SALON / "out"
    a = cv2.imread(str(out / "panorama_arcore.jpg"))[:, :, ::-1]
    b = cv2.imread(str(out / "panorama.jpg"))[:, :, ::-1]
    fig, axes = plt.subplots(2, 1, figsize=(11, 11.4), dpi=130)
    for ax, img, title in [
        (axes[0], a, "Yalnız ARCore pozlarıyla: harita sıfırlanınca yön de değişir, görüntüler ikiye katlanır"),
        (axes[1], b, "SIFT + RANSAC + demet ayarlamasıyla düzeltilmiş yönelimler: ışın uyumsuzluğu 1,21° → 0,21°"),
    ]:
        ax.imshow(img)
        ax.set_title(title, loc="left", color=INK)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "panorama_arcore_vs_duzeltilmis.jpg", pil_kwargs={"quality": 90})
    plt.close(fig)


def fig_matches() -> None:
    img = cv2.imread(str(SESSIONS / SALON / "out" / "refine_matches.jpg"))[:, :, ::-1]
    img = img[40:]  # сверху на картинке пайплайна подпись транслитом — срезаем, подпись даёт заголовок
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=130)
    ax.imshow(img)
    ax.set_title("SIFT eşleşmeleri: iki karede aynı noktalar (yalnız RANSAC'tan geçen inlier'lar çizildi)", loc="left", color=INK)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "sift_eslesmeleri.jpg", pil_kwargs={"quality": 90})
    plt.close(fig)


def fig_gains() -> None:
    sid = DAY
    rad = json.loads((SESSIONS / sid / "out" / "radiometry.json").read_text(encoding="utf-8"))
    gains = {int(k): np.array(v) for k, v in rad["log2_gain"].items()}
    frames = [f for f in load_session(SESSIONS / sid).frames if f.n in gains]
    n = np.array([f.n for f in frames])
    g = np.array([gains[f.n] for f in frames])
    lum = g @ np.array([0.2126, 0.7152, 0.0722])

    fig, a1 = plt.subplots(figsize=(11, 4.6), dpi=130)
    for c, color, name in [(0, "#d64545", "R"), (1, "#2e9e4f", "G"), (2, "#3d6fd6", "B")]:
        a1.plot(n, g[:, c], ".", ms=3, color=color, alpha=0.45, label=f"kanal {name}")
    a1.plot(n, lum, "-", color=INK, lw=1.3, label="parlaklık (Y)")
    a1.set_ylabel("kare kazancı log₂ g, EV")
    a1.set_xlabel("kare numarası")
    a1.set_title(f"Otomatik pozlama {tr_num(lum.max() - lum.min())} EV aralığında değişti (gündüz)", loc="left", color=INK)
    a1.legend(fontsize=9, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False)
    lo = int(np.argmin(lum))
    a1.annotate("pencereye bakarken kamera\npozlamayı ~5 EV düşürür", xy=(n[lo], lum[lo]), xytext=(n[lo] + 18, lum[lo] + 1.2),
                fontsize=9.5, color=QUIET, arrowprops=dict(arrowstyle="-", color=QUIET, lw=0.8))
    a1.grid(alpha=0.35, color=GRID)
    fig.tight_layout()
    fig.savefig(OUT / "kare_kazanclari.png")
    plt.close(fig)


def fig_hdr() -> None:
    out = SESSIONS / DAY / "out"
    rgb = np.load(out / "radiance.npy")
    clipped = cv2.imread(str(out / "clipped.png"), cv2.IMREAD_GRAYSCALE) > 0
    observed = rgb.sum(axis=2) > 0
    Y = luminance(rgb)
    med = np.median(Y[observed & (Y > 0)])
    stops = np.log2(np.maximum(Y, med * 2.0**-8) / med)
    stops[~observed] = np.nan
    H, W = Y.shape
    fig, ax = plt.subplots(figsize=(11, 6), dpi=130)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#3a3a3a")
    im = ax.imshow(stops, cmap=cmap, vmin=-5, vmax=max(6, float(np.nanpercentile(stops, 99.95))))
    if clipped.any():
        ax.contour(clipped.astype(float), levels=[0.5], colors="#7fe0ff", linewidths=0.9)
    lat_lines(ax, W, H)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("HDR panorama: parlaklık, sahnenin medyanına göre EV (mavi kontur: tüm karelerde doymuş, yalnız alt sınır bilinir)",
                 loc="left", color=INK, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.025, label="EV (1 EV = 2 kat ışık)")
    fig.tight_layout()
    fig.savefig(OUT / "hdr_parlaklik.png")
    plt.close(fig)


def fig_lights(sid: str, name: str, title: str) -> tuple[dict, dict]:
    data, ex = estimate_params(SESSIONS / sid, log=lambda *a, **k: None)
    rgb, info = ex["rgb"], ex["info"]
    H, W = rgb.shape[:2]
    base = tonemap(rgb, data["display_exposure"]) * 0.6
    det = {d.id: d for d in ex["lights_det"]}
    fig, ax = plt.subplots(figsize=(11, 6.1), dpi=130)
    ax.imshow(np.clip(base, 0, 1))
    lat_lines(ax, W, H, color="#cfcfcf")
    placed: list[tuple[float, float, float, float]] = []
    for l in data["lights"]:
        d = det.get(l["id"])
        if d is None:
            continue
        kind = "weak" if l.get("ignored") else ("lamp" if l["type"] == "point" else "window")
        color = {"lamp": LAMP, "window": WINDOW, "weak": WEAK}[kind]
        ax.contour((info["_label"] == l["id"]).astype(float), levels=[0.5], colors=color, linewidths=1.6)
        x, y = dirs_to_equirect(np.array(d.core_direction if kind == "lamp" else d.direction), W, H)
        x, y = float(x), float(y)
        ax.plot(x, y, "+", color="white", ms=12, mew=2)
        if kind == "lamp":
            lines = [f"#{l['id']} lamba", f"{l['cct_k']} K", f"I/E_fon = {tr_num(l['ratio_to_ambient'], 3)}"]
        elif kind == "window":
            lines = [f"#{l['id']} pencere", f"{l['cct_k']} K", f"E/E_fon = {tr_num(l['ratio_to_ambient'], 3)}"]
        else:
            lines = [f"#{l['id']} zayıf", "fonda bırakıldı"]
        # рамка подписи в долях панорамы (~0,11 W × 0,12 H); пробуем справа-сверху, справа-снизу, слева-сверху,
        # слева-снизу — первое место, которое не налезает на уже поставленные подписи и не выходит за край
        bw, bh, gap = 0.11 * W, 0.12 * H, 0.008 * W
        hit = lambda r: any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in placed)  # noqa: E731
        options = []
        for step in range(4):  # дальше от маркера — с выноской
            for side in (("left", "right") if x > 0.78 * W else ("right", "left")):
                for up in (True, False):
                    x0 = x + gap if side == "right" else x - gap - bw
                    y0 = y - gap - bh - step * bh if up else y + gap + step * bh
                    options.append(((x0, y0, x0 + bw, y0 + bh), side, up))
        fits = [o for o in options if o[0][0] >= 0 and o[0][2] <= W and o[0][1] >= 0 and o[0][3] <= H and not hit(o[0])]
        box, side, up = (fits or options)[0]
        placed.append(box)
        tx, ty = (box[0] if side == "right" else box[2]), (box[3] if up else box[1])
        if abs(ty - (y - gap if up else y + gap)) > 1:
            ax.plot([x, tx], [y, ty], color=color, lw=0.9)
        ax.text(tx, ty, "\n".join(lines), color="white", fontsize=9.5,
                ha="left" if side == "right" else "right", va="bottom" if up else "top",
                bbox=dict(boxstyle="round,pad=0.3", fc=(0, 0, 0, 0.55), ec=color, lw=1.2))
    ax.plot([], [], color=LAMP, lw=2, label="lamba → PointLight")
    ax.plot([], [], color=WINDOW, lw=2, label="pencere / gökyüzü → DirectionalLight")
    ax.plot([], [], color=WEAK, lw=2, label="zayıf leke → fon ışığında kalır")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.85)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / name, pil_kwargs={"quality": 90})
    plt.close(fig)
    return data, ex


def fig_ambient(data: dict, ex: dict) -> None:
    env, sh = ex["env"], np.asarray(data["ambient"]["sh9_rgb"])
    h, w = env.shape[:2]
    lam, phi = equirect_angles(w, h)
    recon = np.maximum(sh_irradiance(sh, dirs_from_angles(lam, phi)), 0) / np.pi  # белая матовая поверхность, нормаль = направление
    exp = data["display_exposure"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 9.2), dpi=130)
    a1.imshow(tonemap(env, exp))
    a1.set_title("Fon: lamba çekirdekleri ve pencereler çıkarılmış, delikler doldurulmuş panorama", loc="left", color=INK)
    a2.imshow(tonemap(recon, exp))
    a2.set_title("9 SH katsayısından: o yöne bakan beyaz mat yüzeyin parlaklığı (E/π) — dağınık ışık için yeterli", loc="left", color=INK)
    for a in (a1, a2):
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fon_9sh.jpg", pil_kwargs={"quality": 90})
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_panorama()
    fig_matches()
    fig_gains()
    fig_hdr()
    fig_lights(DAY, "kaynaklar_gunduz.jpg", "Gündüz: iki pencere bulundu ve parametreleri hesaplandı")
    data, ex = fig_lights(EVENING, "kaynaklar_aksam.jpg", "Akşam: tavan lambaları ve pencereler, parametreleriyle")
    fig_ambient(data, ex)
    for p in sorted(OUT.iterdir()):
        print(p.relative_to(ROOT), f"{p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
