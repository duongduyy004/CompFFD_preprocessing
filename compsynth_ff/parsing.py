"""Face parsing: interface + BiSeNet (facexlib), nhãn CelebAMask-HQ 19 lớp.

Trạng thái: chưa chạy thử trên FF++. Thứ tự nhãn của facexlib bisenet CHƯA KIỂM CHỨNG; kiểm ở `smoke`.
0 nền, 1 skin, 2 l_brow, 3 r_brow, 4 l_eye, 5 r_eye, 6 eye_g, 7 l_ear, 8 r_ear, 9 ear_r, 10 nose,
11 mouth, 12 u_lip, 13 l_lip, 14 neck, 15 neck_l, 16 cloth, 17 hair, 18 hat.
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

FACE = {1, 2, 3, 4, 5, 10, 11, 12, 13}
EYES = {2, 3, 4, 5}
NOSE = {10}
MOUTH = {11, 12, 13}
OCCLUDERS = {6, 17, 18}


class FaceParser(Protocol):
    def parse(self, imgs_bgr: list) -> list: ...


class BiSeNetParser:
    """BiSeNet (facexlib). Chỉ chạy trên máy có torch/facexlib."""

    def __init__(self, device: str = "cuda"):
        from facexlib.parsing import init_parsing_model  # noqa: import muộn

        self.device = device
        self.model = init_parsing_model(model_name="bisenet", device=device)
        self.model.eval()

    def parse(self, imgs_bgr: list) -> list:
        import torch

        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        batch = []
        for im in imgs_bgr:
            x = cv2.resize(im, (512, 512), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
            batch.append(((x - mean) / std).transpose(2, 0, 1))
        with torch.no_grad():
            t = torch.from_numpy(np.stack(batch)).to(self.device)
            out = self.model(t)[0]
            lab = out.argmax(1).cpu().numpy().astype(np.uint8)
        return [cv2.resize(l, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                for l, im in zip(lab, imgs_bgr)]
