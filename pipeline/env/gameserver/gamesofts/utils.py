"""Colour conversion of frames (ARC-AGI-3 palette of 16 colours)."""

from __future__ import annotations

import numpy as np

# RGB of colour indices 0 to 15
ARC_PALETTE: list[tuple[int, int, int]] = [
    (0xFF, 0xFF, 0xFF),  # 0  White
    (0xCC, 0xCC, 0xCC),  # 1  Off-white
    (0x99, 0x99, 0x99),  # 2  Neutral light
    (0x66, 0x66, 0x66),  # 3  Neutral
    (0x33, 0x33, 0x33),  # 4  Off-black
    (0x00, 0x00, 0x00),  # 5  Black
    (0xE5, 0x3A, 0xA3),  # 6  Magenta
    (0xFF, 0x7B, 0xCC),  # 7  Magenta light
    (0xF9, 0x3C, 0x31),  # 8  Red
    (0x1E, 0x93, 0xFF),  # 9  Blue
    (0x88, 0xD8, 0xF1),  # 10 Blue light
    (0xFF, 0xDC, 0x00),  # 11 Yellow
    (0xFF, 0x85, 0x1B),  # 12 Orange
    (0x92, 0x12, 0x31),  # 13 Maroon
    (0x4F, 0xCC, 0x30),  # 14 Green
    (0xA3, 0x56, 0xD6),  # 15 Purple
]

_PALETTE_NP = np.array(ARC_PALETTE, dtype=np.uint8)  # shape (16, 3)


def array_to_rgb(arr: np.ndarray) -> np.ndarray:
    """(H, W) colour indices -> (H, W, 3) uint8 RGB; an (H, W, 3) array is returned as uint8."""
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr.astype(np.uint8)
    flat = arr.reshape(arr.shape[-2], arr.shape[-1])
    idx  = flat.clip(0, 15).astype(np.int32)
    return _PALETTE_NP[idx]
