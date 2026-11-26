import numpy as np
import pytest

from rf import (array_factor, beamwidth_and_sidelobe, input_impedance, microstrip_width, microstrip_z0,
                patch_antenna, stub_match, vswr)


def test_uniform_array_matches_textbook_values():
    width, sidelobe = beamwidth_and_sidelobe(16)
    assert width == pytest.approx(np.degrees(0.886 / (16 * 0.5)), rel=0.01)
    assert sidelobe == pytest.approx(-13.15, abs=0.15)


def test_taper_lowers_sidelobes_and_widens_beam():
    plain, tapered = beamwidth_and_sidelobe(16), beamwidth_and_sidelobe(16, weights=np.hamming(16))
    assert tapered[1] < plain[1] - 20 and tapered[0] > plain[0]


def test_steering_moves_the_peak():
    theta = np.linspace(-90, 90, 3601)
    assert theta[np.argmax(array_factor(theta, 8, steer_deg=30))] == pytest.approx(30, abs=0.1)


def test_patch_matches_balanis_example():
    # Balanis, Antenna Theory, example 14.1: 10 GHz, er 2.2, h 1.588 mm -> W 11.86 mm, L 9.06 mm
    w, length, _ = patch_antenna(10e9, 2.2, 1.588e-3)
    assert w * 1000 == pytest.approx(11.86, abs=0.02)
    assert length * 1000 == pytest.approx(9.06, abs=0.03)


def test_microstrip_width_inverts_impedance():
    w = microstrip_width(50, 1.6e-3, 4.4)
    assert microstrip_z0(w, 1.6e-3, 4.4) == pytest.approx(50, abs=1e-6)
    assert w * 1000 == pytest.approx(3.06, abs=0.1)      # usual 50 ohm track on 1.6 mm FR-4


def test_quarter_wave_transformer():
    assert input_impedance(100, 70.7107, 0.25) == pytest.approx(50, abs=1e-3)


@pytest.mark.parametrize("load", [100 + 0j, 25 - 40j, 60 + 80j, 10 + 5j, 50 + 50j])
def test_stub_match_gives_unity_vswr(load):
    solutions = stub_match(load)
    assert solutions
    for distance, stub in solutions:
        y = 1 / input_impedance(load, 50, distance) + 1 / (1j * 50 * np.tan(2 * np.pi * stub))
        assert vswr(1 / y) == pytest.approx(1, abs=1e-6)
