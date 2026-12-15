"""Causality and sample-vs-window comparisons for the exploratory response forecast."""
import numpy as np
import pytest

from tools.horizon_survival import forecast, summarize


def test_weight_is_inclusive_survival_and_never_changes_x():
    original = np.tile([2., -1.], (8, 1))
    p = [.25, .5, 0., 0., 0., 0., 0., .125, .125]
    result, weights = forecast(original, p)
    assert np.array_equal(result[:, 0], original[:, 0])
    assert np.array_equal(weights, [.75]+[.25]*6+[.125])
    assert np.array_equal(result[:, 1], -weights)
    assert np.all(original[:, 1] == -1.)
    assert np.array_equal(forecast(original, [0.]*8+[1.])[0], original)
    assert np.all(forecast(original, [1.]+[0.]*8)[0][:, 1] == 0.)
    with pytest.raises(ValueError):
        forecast(original, [0.]*9)


def test_contact_only_stratifies_sample_times_and_window_means():
    a = dict(observed_z_mm=[2.]*3+[0.]*5, kernel_z_mm=[2.]*8, weighted_z_mm=[1.]*8,
             first_contact_ms=80)
    b = dict(a, first_contact_ms=None)
    report = summarize([a, b])
    first = report["first_80ms"]["all"]
    assert first["mae_mm"] == {"kernel": .5, "survival": 1., "zero": 1.5}
    assert first["survival_vs_kernel"]["points"] == dict(wins=2, ties=0, losses=6)
    assert first["survival_vs_kernel"]["windows"] == dict(wins=0, ties=0, losses=2)
    assert report["full_160ms"]["all"]["survival_vs_kernel"]["windows"]["wins"] == 2
    assert report["full_160ms"]["at_or_after_contact"]["points"] == 5
    assert report["by_ms"]["80"]["at_or_after_contact"]["windows"] == 1
    assert report["by_ms"]["60"]["at_or_after_contact"]["mae_mm"]["survival"] is None
    assert summarize([a])["full_160ms"]["all"] == summarize([b])["full_160ms"]["all"]
