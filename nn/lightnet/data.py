"""Примеры для обучения: HDR-панорама → «кадр камеры планшета» + правильный ответ (свет).

Свет описываем так же, как его показывает наш AR-просмотрщик (web/src/ar/viewer.js): фон — 9 сферических гармоник
(как LightProbe в three.js) плюс один главный источник — направленный свет с освещённостью E (как окно на этапе 5).
Главный источник и фон без него ищем теми же функциями, что в проекте по компьютерному зрению (cv/pipeline),
поэтому ответ модели можно прямо подставить в просмотрщик.

Система координат ответа — «по курсу камеры»: вертикаль — настоящая (её в AR знает ARCore), а долгота отсчитывается
от направления, куда смотрит камера. Модель не может знать, где в комнате «север», — только что видно в кадре;
в AR ответ поворачивается обратно по курсу камеры из позы ARCore.

Яркость — в единицах кадра: панорама умножена на экспозицию e, с которой «снят» этот кадр. Тогда пиксель кадра ≈
sRGB(обрезка(e·L)), и свет в тех же единицах рендерится без подгонки экспозиции.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cv"))
from pipeline.detect import detect_lights  # noqa: E402
from pipeline.geometry import dirs_from_angles, equirect_angles, solid_angle_map  # noqa: E402
from pipeline.params import remove_lights, sh_basis, sh_irradiance  # noqa: E402
from pipeline.radiometry import luminance  # noqa: E402

# камера планшета (Galaxy Tab A8, альбомная ориентация): 67,2°×45,1°, 1728×1080 → вход модели 192×120
CAM_W, CAM_H, HFOV_DEG = 192, 120, 67.2
PANO_W = 1024  # панорама для поиска света и для «съёмки» кадров (≈ 2,8 пикселя на градус — как у кадра)
ENV_W = 256  # фон для гармоник
NORMALS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)  # для оценки


# ---------- ответ по панораме ----------

@dataclass
class PanoLight:
    env: np.ndarray  # фон без главного источника, ENV_W×ENV_W/2×3 (единицы панорамы)
    main_dir: np.ndarray  # направление на главный источник (система панорамы), единичный вектор
    main_E: np.ndarray  # его освещённость на поверхности, обращённой к нему, RGB
    main_size_deg: float
    has_main: bool


def rot_y(theta: float) -> np.ndarray:
    """Поворот вокруг вертикали, как Object3D.rotation.y в three.js (сдвигает долготу на −θ)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def panorama_light(rgb: np.ndarray) -> PanoLight:
    """Главный источник — самый сильный найденный по cv/pipeline/detect.py (у Poly Haven честный HDR, пересвета нет);
    его освещённость — как у окна на этапе 5: Σ L·max(0, cos)·Δω по его области."""
    small = cv2.resize(rgb.astype(np.float32), (PANO_W, PANO_W // 2), interpolation=cv2.INTER_AREA)
    H, W = small.shape[:2]
    observed = luminance(small) > 0
    lights, info = detect_lights(small, np.zeros((H, W), bool), observed=observed)
    lam, phi = equirect_angles(W, H)
    dirs = dirs_from_angles(lam, phi)
    sa = solid_angle_map(W, H)
    best, best_E, best_mask = None, 0.0, None
    for l in lights:
        m = info["_label"] == l.id
        L = small[m].astype(np.float64)
        w = luminance(L.astype(np.float32)) * sa[m]
        c = (dirs[m] * w[:, None]).sum(0)
        c /= np.linalg.norm(c) or 1
        E = (L * (sa[m] * np.maximum(dirs[m] @ c, 0))[:, None]).sum(0)
        Ey = float(luminance(E.astype(np.float32)[None])[0])
        if Ey > best_E:
            best, best_E, best_mask = (c, E, max(l.size_deg)), Ey, m
    if best is None:
        env = cv2.resize(small, (ENV_W, ENV_W // 2), interpolation=cv2.INTER_AREA)
        return PanoLight(env, np.array([0.0, 1.0, 0.0]), np.zeros(3), 0.0, False)
    env = remove_lights(small, best_mask, out_w=ENV_W)
    return PanoLight(env, best[0], best[1], float(best[2]), True)


_ENV_B = None


def sh_of_env(env: np.ndarray) -> np.ndarray:
    """9×3 гармоник фона (базис three.js, как cv/pipeline/params.py)."""
    global _ENV_B
    H, W = env.shape[:2]
    if _ENV_B is None or _ENV_B.shape[:2] != (H, W):
        lam, phi = equirect_angles(W, H)
        _ENV_B = sh_basis(dirs_from_angles(lam, phi)) * solid_angle_map(W, H)[..., None]
    return np.einsum("hwk,hwc->kc", _ENV_B, env.astype(np.float64))


def irradiance_on_normals(sh: np.ndarray, main_dir: np.ndarray, main_E: np.ndarray, normals=NORMALS) -> np.ndarray:
    """Освещённость граней «кубика» (6 нормалей): фон + главный источник. Для оценки: как бы ошиблась заливка
    белой болванки."""
    amb = np.maximum(sh_irradiance(sh, normals), 0)
    direct = np.maximum(normals @ main_dir, 0)[:, None] * main_E[None, :]
    return amb + direct


# ---------- «съёмка» кадра камерой планшета ----------

def camera_rotation(heading: float, pitch: float, roll: float) -> np.ndarray:
    """Камера → мир панорамы. Курс heading — долгота, куда смотрит камера; наклон pitch — вверх положительный."""
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rot_y(-heading) @ Rx @ Rz


_RAYS = None


def render_crop(pano: np.ndarray, heading: float, pitch: float, roll: float) -> np.ndarray:
    """Перспективный HDR-кадр CAM_W×CAM_H из панорамы (наше equirect: долгота от −z, строка 0 — верх)."""
    global _RAYS
    if _RAYS is None:
        f = (CAM_W / 2) / np.tan(np.radians(HFOV_DEG) / 2)
        ys, xs = np.mgrid[0:CAM_H, 0:CAM_W]
        _RAYS = np.stack([(xs + 0.5 - CAM_W / 2) / f, -(ys + 0.5 - CAM_H / 2) / f, -np.ones_like(xs, float)], -1)
        _RAYS /= np.linalg.norm(_RAYS, axis=-1, keepdims=True)
    d = _RAYS @ camera_rotation(heading, pitch, roll).T
    H, W = pano.shape[:2]
    lon = np.arctan2(d[..., 0], -d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    mx = ((lon + np.pi) / (2 * np.pi) * W - 0.5).astype(np.float32)
    my = ((np.pi / 2 - lat) / np.pi * H - 0.5).astype(np.float32)
    return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def srgb_encode(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def tone_shoulder(x: np.ndarray, knee: float, reach: float) -> np.ndarray:
    """Мягкое «плечо» тоновой кривой: до knee — линейно, выше — плавно к 1 (как сжимают света камеры смартфонов).
    reach — во сколько «запасов» (1 − knee) яркости выше колена кривая подходит к белому (≈ 95 % на 3·reach)."""
    over = np.maximum(x - knee, 0)
    return np.where(x <= knee, x, knee + (1 - knee) * (1 - np.exp(-over / ((1 - knee) * reach))))


def simulate_camera(hdr: np.ndarray, rng: np.random.Generator, tone: str = "soft") -> tuple[np.ndarray, float]:
    """Как снимает планшет: автоэкспозиция (середина кадра → серый 18 %, с разбросом), тоновая кривая, sRGB, шум, JPEG.
    tone="soft" — мягкое плечо со случайными параметрами: камера планшета, как у смартфонов, не обрезает света,
    а сжимает их (в наших съёмках пересвечено обычно 0 % кадра, в худших 1–9 %; с жёсткой обрезкой имитация давала
    5 % и 25 %, и модель занижала свет на настоящих кадрах вдвое). tone="clip" — жёсткая обрезка, как было.
    Возвращает 8-битный RGB-кадр и экспозицию e (до тоновой кривой кадр ≈ e·L)."""
    Y = luminance(hdr)
    e = 0.18 / max(float(np.median(Y)), 1e-6) * 2.0 ** rng.normal(0, 0.5)
    lin = hdr * e
    lin = lin + rng.normal(0, 0.004, lin.shape) * np.sqrt(np.clip(lin, 0, 1) + 0.01)  # шум сенсора
    if tone == "soft":
        lin = tone_shoulder(np.maximum(lin, 0), knee=rng.uniform(0.45, 0.8), reach=rng.uniform(4.0, 16.0))
    img = (srgb_encode(lin) * 255 + 0.5).astype(np.uint8)
    q = int(rng.integers(80, 96))
    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    return np.ascontiguousarray(img), e


# ---------- примеры одной панорамы ----------

def make_examples(pano_rgb: np.ndarray, n: int, rng: np.random.Generator, tone: str = "soft") -> dict:
    """n кадров из одной панорамы: изображения и ответы в системе «по курсу камеры», в единицах кадра."""
    pl = panorama_light(pano_rgb)
    pano = cv2.resize(pano_rgb.astype(np.float32), (PANO_W, PANO_W // 2), interpolation=cv2.INTER_AREA)
    out = {k: [] for k in ("image", "sh", "main_dir", "main_E", "w_dir", "pitch", "roll", "heading", "exposure")}
    amb_scale = float(np.max(luminance(irradiance_on_normals(sh_of_env(pl.env), pl.main_dir, np.zeros(3)).astype(np.float32))))
    main_y = float(luminance(pl.main_E.astype(np.float32)[None])[0])
    # вес направления: у слабого «главного» источника (ровный пасмурный свет) направление почти ничего не значит
    frac = main_y / (main_y + amb_scale + 1e-9)
    w_dir = float(np.clip((frac - 0.15) / 0.25, 0, 1)) if pl.has_main else 0.0
    for _ in range(n):
        heading = rng.uniform(-np.pi, np.pi)
        pitch = np.radians(rng.uniform(-35, 35))
        roll = np.radians(rng.normal(0, 3))
        img, e = simulate_camera(render_crop(pano, heading, pitch, roll), rng, tone)
        # ответ — в системе «по курсу камеры»: долгота отсчитывается от направления взгляда
        shift = int(round(heading / (2 * np.pi) * ENV_W))
        sh = sh_of_env(np.roll(pl.env, -shift, axis=1)) * e
        out["image"].append(img)
        out["sh"].append(sh.astype(np.float32))
        out["main_dir"].append((rot_y(heading) @ pl.main_dir).astype(np.float32))
        out["main_E"].append((pl.main_E * e).astype(np.float32))
        out["w_dir"].append(w_dir)
        out["pitch"].append(pitch)
        out["roll"].append(roll)
        out["heading"].append(heading)
        out["exposure"].append(e)
    res = {k: np.asarray(v, np.uint8 if k == "image" else np.float32) for k, v in out.items()}
    res["pano_main_dir"] = pl.main_dir.astype(np.float32)
    res["pano_main_E"] = pl.main_E.astype(np.float32)
    res["pano_main_size_deg"] = np.float32(pl.main_size_deg)
    return res
