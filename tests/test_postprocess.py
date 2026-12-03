"""Testes do pós-processamento (ano de início e idade da regeneração, PLANO §4.3)."""
import numpy as np

from terrafm_temporal.postprocess import onset_year, regeneration_age, stable_forest

YEARS = list(range(2017, 2026))


def _y(bits):
    return np.array(bits, dtype=bool)


def test_onset_basic():
    assert onset_year(_y([0, 0, 1, 1, 1, 1, 1, 1, 1]), YEARS) == 2019


def test_onset_requires_k_consecutive():
    # o 1 isolado de 2018 não vale
    assert onset_year(_y([0, 1, 0, 1, 1, 1, 1, 1, 1]), YEARS) == 2020


def test_onset_window_limits():
    assert onset_year(_y([0, 0, 0, 0, 0, 0, 0, 0, 1]), YEARS) == 0  # início em 2025
    assert onset_year(_y([1] * 9), YEARS) == 0  # floresta desde 2017


def test_onset_k3():
    assert onset_year(_y([0, 0, 1, 1, 0, 0, 0, 0, 0]), YEARS, k=3) == 0
    assert onset_year(_y([0, 0, 1, 1, 1, 0, 0, 0, 0]), YEARS, k=3) == 2019
    # início em 2024 não tem 3 anos disponíveis
    assert onset_year(_y([0, 0, 0, 0, 0, 0, 0, 1, 1]), YEARS, k=3) == 0


def test_onset_first_event_wins():
    assert onset_year(_y([0, 1, 1, 0, 0, 1, 1, 1, 1]), YEARS) == 2018


def test_onset_vectorized_spatial_axes():
    yhat = np.zeros((9, 2, 3), dtype=bool)
    yhat[2:, 0, 1] = True
    out = onset_year(yhat, YEARS)
    assert out.shape == (2, 3) and out.dtype == np.int16
    assert out[0, 1] == 2019 and out.sum() == 2019


def test_age_and_stable_forest():
    onset = np.array([2019, 0], dtype=np.int16)
    assert regeneration_age(onset).tolist() == [6, -1]
    assert bool(stable_forest(np.ones((9,), dtype=bool)))
    assert not bool(stable_forest(_y([0, 1, 1, 1, 1, 1, 1, 1, 1])))
