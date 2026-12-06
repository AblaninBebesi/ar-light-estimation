"""LightNet: кадр камеры → освещение (фон 9 гармоник + главный направленный источник).

Основа — предобученная на ImageNet сеть (MobileNetV3-Large по умолчанию: лёгкая, пойдёт и в браузер планшета).
К её признакам добавляем наклон и крен камеры — их в AR знает ARCore, а из одной картинки они угадываются хуже.
Выход — 33 числа:
  log_c00 (3)  — логарифм нулевой гармоники фона по каналам (общая яркость фона, в единицах кадра);
  shn (24)     — остальные 8 гармоник, делённые на нулевую (форма фона: откуда светлее, независимо от яркости);
  dir (3)      — направление на главный источник (единичный вектор, система «по курсу камеры»);
  log_E (3)    — логарифм его освещённости (с небольшой добавкой фона, чтобы слабый источник не давал −∞).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

E_FLOOR = 0.05  # log_E = log(E + E_FLOOR·c00)
SH_FLIP = [2, 3, 6]  # в shn (гармоники 1..8): x, xy, xz — меняют знак при отражении кадра по горизонтали


class LightNet(nn.Module):
    def __init__(self, backbone: str = "mobilenet_v3_large", pretrained: bool = True):
        super().__init__()
        if backbone == "mobilenet_v3_large":
            m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
            self.features, feat = m.features, 960
        elif backbone == "resnet18":
            m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            self.features, feat = nn.Sequential(*list(m.children())[:-2]), 512
        else:
            raise ValueError(backbone)
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Linear(feat + 4, 512), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(512, 33))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img_u8: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> dict:
        """img_u8 — N×H×W×3 (uint8, как кадр камеры), pitch/roll — радианы."""
        x = img_u8.permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        f = self.pool(self.features(x)).flatten(1)
        g = torch.stack([torch.sin(pitch), torch.cos(pitch), torch.sin(roll), torch.cos(roll)], 1)
        o = self.head(torch.cat([f, g], 1))
        return {"log_c00": o[:, 0:3], "shn": o[:, 3:27], "dir": F.normalize(o[:, 27:30], dim=1), "log_E": o[:, 30:33]}


# ---------- ответы ↔ выходы ----------

def targets_from_labels(sh: torch.Tensor, main_dir: torch.Tensor, main_E: torch.Tensor) -> dict:
    c00 = sh[:, 0, :].clamp_min(1e-4)
    return {"log_c00": torch.log(c00), "shn": (sh[:, 1:, :] / c00[:, None, :]).reshape(len(sh), 24),
            "dir": main_dir, "log_E": torch.log(main_E + E_FLOOR * c00)}


def lighting_from_outputs(o: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Выходы → (sh N×9×3, main_dir N×3, main_E N×3) в единицах кадра."""
    c00 = torch.exp(o["log_c00"])
    sh = torch.cat([c00[:, None, :], o["shn"].reshape(-1, 8, 3) * c00[:, None, :]], 1)
    E = (torch.exp(o["log_E"]) - E_FLOOR * c00).clamp_min(0)
    return sh, o["dir"], E


def flip_horizontal(img, pitch, roll, t: dict):
    """Отражение кадра по горизонтали вместе с ответами: x → −x."""
    t = {k: v.clone() for k, v in t.items()}
    t["dir"][:, 0] *= -1
    shn = t["shn"].reshape(-1, 8, 3)
    shn[:, SH_FLIP, :] *= -1
    t["shn"] = shn.reshape(-1, 24)
    return img.flip(2), pitch, -roll, t


def loss_fn(o: dict, t: dict, w_dir: torch.Tensor) -> tuple[torch.Tensor, dict]:
    l_c00 = (o["log_c00"] - t["log_c00"]).abs().mean()
    l_shn = (o["shn"] - t["shn"]).abs().mean()
    cos = (o["dir"] * t["dir"]).sum(1).clamp(-1, 1)
    l_dir = (w_dir * (1 - cos)).sum() / (w_dir.sum() + 1e-6)
    l_E = (o["log_E"] - t["log_E"]).abs().mean()
    total = l_c00 + l_shn + 2.0 * l_dir + l_E
    return total, {"c00": l_c00.item(), "shn": l_shn.item(), "dir": l_dir.item(), "E": l_E.item()}


# освещённость «кубика» (6 нормалей) — общая мера «как ошиблась бы заливка болванки»
_NORMALS = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=torch.float32)


def irradiance_on_normals(sh: torch.Tensor, d: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    """N×6×3: фон (формула освещённости от гармоник, как в three.js) + главный источник."""
    n = _NORMALS.to(sh.device)
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    c = sh  # N×9×3
    k = torch.stack([0.886227 * torch.ones_like(x), 2 * 0.511664 * y, 2 * 0.511664 * z, 2 * 0.511664 * x,
                     2 * 0.429043 * x * y, 2 * 0.429043 * y * z, 0.743125 * z * z - 0.247708, 2 * 0.429043 * x * z,
                     0.429043 * (x * x - y * y)], 1)  # 6×9
    amb = torch.einsum("jk,nkc->njc", k, c).clamp_min(0)
    direct = (d @ n.T).clamp_min(0)[:, :, None] * E[:, None, :]
    return amb + direct
