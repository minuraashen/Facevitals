"""Lined-up face grid on a synthetic picture (no real face)."""

import cv2
import numpy as np

from facevitals.methods.patch_net.core import CELLS, PLACES, POINTS, align, face_grid


def test_grid_follows_a_turned_and_moved_face():
    rng = np.random.default_rng(1)
    cells = rng.integers(40, 220, (CELLS, CELLS, 3), dtype=np.uint8)
    flat = np.kron(cells, np.ones((40, 40, 1), np.uint8))  # a "face" of 240 x 240 pixels with one colour per cell
    m = cv2.getRotationMatrix2D((120, 120), 12, 1.1)
    m[:, 2] += (150, 90)
    picture = cv2.warpAffine(flat, m, (560, 460), flags=cv2.INTER_LINEAR)
    lm = np.zeros((478, 2))
    lm[list(POINTS)] = (PLACES * 240 - 0.5) @ m[:, :2].T + m[:, 2]
    got = face_grid(picture, lm)
    # cell averages agree up to the blur at cell borders, in the right order and with the right channels
    assert np.abs(got - cells.reshape(-1, 3)).max() < 6
    assert np.isnan(face_grid(picture, None)).all()


def test_align_is_exact_for_a_pure_turn_and_resize():
    a = 0.3
    p = PLACES @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) * 300 + (20, 50)
    m = align(p, PLACES)
    assert np.allclose(p @ m[:, :2].T + m[:, 2], PLACES)
