import numpy as np

from dreams import contracts as K


def test_clamp_base_flux_raises_low_flux_to_limit():
    fb = np.array([4.0, 10.0])
    fe = np.array([1.0, 1.0])
    f_lim = 5.0
    fbc, fec = K.clamp_base_flux(fb, fe, f_lim)
    assert np.allclose(fbc, [5.0, 10.0])
    assert fec[0] > 1.0
    assert fec[1] == 1.0


def test_mag_from_diff_and_emag():
    mag, flux = K.mag_from_diff(28.0, 100.0, 10.0)
    assert np.isclose(flux, 90.0)
    assert np.isclose(mag, 28.0 - 2.5 * np.log10(90.0))
    assert np.isfinite(K.emag_from_ferr(90.0, 1.0))


def test_phase_and_binned_amplitude():
    t = np.linspace(0, 60.0 * 180.0, 1200)
    p_min = 10.0
    mag = 18.0 + 0.2 * np.sin(2 * np.pi * t / (p_min * 60.0))
    amp, nb = K.amp_binned(t, mag, p_min)
    assert np.isfinite(amp)
    assert 0.2 < amp < 0.6
    assert nb >= K.AMP_MIN_BINS


def test_depth_zone():
    assert K.depth_zone(20.0) == "core"
    assert K.depth_zone(21.2) == "ext"
    assert K.depth_zone(23.0) == "beyond"
    assert K.depth_zone(None) is None


def test_alias_period_flags_day_harmonics():
    assert K.is_alias_period(720.0)
    assert K.is_alias_period(1440.0)
    assert not K.is_alias_period(10.0)
