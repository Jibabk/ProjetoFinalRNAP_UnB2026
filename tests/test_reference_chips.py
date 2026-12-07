"""Fichas RGB anuais dos pontos de referência, só com dados sintéticos."""
import numpy as np

from terrafm_temporal.data.reference_chips import FALSE_COLOR, TRUE_COLOR, chip_window, composites, stretch


def test_chip_window_centered_and_clipped():
    assert chip_window(100, 100, 32, 224) == (68, 133, 68, 133)
    assert chip_window(3, 220, 32, 224) == (0, 36, 188, 224)


def test_stretch_maps_range_and_keeps_nodata_black():
    rgb = np.array([[[0.0, 0.0, 0.0], [0.05, 0.10, 0.20], [0.5, 0.5, 0.5]]])
    out = stretch(rgb, np.array([0.05] * 3), np.array([0.25] * 3))
    assert out.dtype == np.uint8
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[0, 1].tolist() == [0, 64, 191]
    assert out[0, 2].tolist() == [255, 255, 255]


def test_composites_share_one_stretch_across_years():
    feat = np.zeros((2, 14, 4, 4), np.float32)
    feat[0, list(TRUE_COLOR)] = 0.05   # ano escuro
    feat[1, list(TRUE_COLOR)] = 0.20   # ano claro
    out = composites(feat, TRUE_COLOR)
    assert out.shape == (2, 4, 4, 3)
    assert out[0].mean() < out[1].mean()  # o realce comum preserva a diferença entre anos


def test_composites_all_nodata_is_black():
    assert composites(np.zeros((3, 14, 5, 5)), FALSE_COLOR).max() == 0
