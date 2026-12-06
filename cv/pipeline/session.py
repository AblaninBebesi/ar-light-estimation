"""Загрузка сессии захвата (data/sessions/<id>/session.json + frames/*.jpg) и отбор кадров."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import Intrinsics, intrinsics_from_projection, mat4


@dataclass
class Frame:
    n: int
    path: Path
    K: Intrinsics
    pose: np.ndarray  # 4×4, камера → мир
    t: float
    angular_speed: float
    light: dict | None = None
    refined: bool = False  # поворот уточнён по изображению (pipeline.refine)

    @property
    def R(self) -> np.ndarray:
        return self.pose[:3, :3]

    @property
    def position(self) -> np.ndarray:
        return self.pose[:3, 3]

    @property
    def forward(self) -> np.ndarray:
        return -self.pose[:3, 2]

    def load_rgb(self) -> np.ndarray:
        """Кадр как float32 RGB в [0, 1] (sRGB, без линеаризации)."""
        bgr = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.path)
        return bgr[:, :, ::-1].astype(np.float32) / 255.0


@dataclass
class Session:
    dir: Path
    data: dict
    frames: list[Frame]
    missing: list[int] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.data.get("id", self.dir.name)

    @property
    def units_per_meter(self) -> float:
        return float(self.data.get("arcoreUnitsPerMeter", 1.0))

    @property
    def floor_y(self) -> float | None:
        return self.data.get("floorY")

    @property
    def out_dir(self) -> Path:
        d = self.dir / "out"
        d.mkdir(exist_ok=True)
        return d


REFINED_FILE = "refined_rotations.json"


def load_session(path: str | Path, refined: bool = True) -> Session:
    """Загрузить сессию. refined=True — подставить уточнённые повороты из out/refined_rotations.json, если он есть."""
    path = Path(path)
    data = json.loads((path / "session.json").read_text(encoding="utf-8"))
    rot = {}
    ref_file = path / "out" / REFINED_FILE
    if refined and ref_file.exists():
        rot = {int(k): np.array(v) for k, v in json.loads(ref_file.read_text(encoding="utf-8"))["rotations"].items()}
        data["_refined"] = True
    frames, missing = [], []
    for f in data["frames"]:
        p = path / f["file"]
        if not p.exists():
            missing.append(f["n"])
            continue
        pose = mat4(f["pose"])
        if f["n"] in rot:
            pose[:3, :3] = rot[f["n"]]
        frames.append(
            Frame(
                n=f["n"],
                path=p,
                K=intrinsics_from_projection(f["proj"], f["w"], f["h"]),
                pose=pose,
                t=f.get("t", 0.0),
                angular_speed=f.get("angularSpeed", 0.0),
                light=f.get("light"),
                refined=f["n"] in rot,
            )
        )
    return Session(dir=path, data=data, frames=frames, missing=missing)


def select_frames(frames: list[Frame], max_speed_deg: float = 25.0):
    """Отбор кадров: слишком быстрый поворот — кадр смазан. Возвращает (оставленные, [(кадр, причина)])."""
    kept, rejected = [], []
    for f in frames:
        if f.angular_speed > max_speed_deg:
            rejected.append((f, f"поворот {f.angular_speed:.0f}°/с"))
        else:
            kept.append(f)
    return kept, rejected


def split_segments(frames: list[Frame], jump_m: float = 0.5, max_speed_mps: float = 0.6, min_step_m: float = 0.1) -> np.ndarray:
    """Номер сегмента для каждого кадра. Новый сегмент начинается:
    * после скачка позиции больше jump_m — ARCore потерял отслеживание и пересобрал карту, позы до и
      после скачка могут быть в разных системах координат (в первую очередь — по курсу);
    * после шага быстрее max_speed_mps (и длиннее min_step_m) — при съёмке на месте так не двигаются,
      это ARCore «плывёт» перед сбросом, и ориентации таких кадров тоже доверять нельзя."""
    seg = np.zeros(len(frames), dtype=int)
    for i in range(1, len(frames)):
        jump = np.linalg.norm(frames[i].position - frames[i - 1].position)
        dt = max((frames[i].t - frames[i - 1].t) / 1000, 1e-3)
        broken = jump > jump_m or (jump > min_step_m and jump / dt > max_speed_mps)
        seg[i] = seg[i - 1] + (1 if broken else 0)
    return seg
