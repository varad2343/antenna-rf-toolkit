"""RF engineering toolkit: antenna arrays, microstrip patch and line design, transmission-line matching."""
import numpy as np

C = 299_792_458.0  # m/s


def array_factor(theta_deg, n, spacing=0.5, steer_deg=0.0, weights=None):
    """Normalised magnitude of a uniform linear array. spacing in wavelengths, angles from broadside."""
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    theta = np.radians(np.atleast_1d(theta_deg))
    phase = 2 * np.pi * spacing * (np.sin(theta) - np.sin(np.radians(steer_deg)))
    return np.abs(np.exp(1j * np.outer(phase, np.arange(n))) @ w) / w.sum()


def beamwidth_and_sidelobe(n, spacing=0.5, weights=None):
    """Half-power beamwidth (degrees) and peak sidelobe level (dB) of a broadside array."""
    theta = np.linspace(-90, 90, 180_001)
    db = 20 * np.log10(array_factor(theta, n, spacing, weights=weights) + 1e-12)
    mid = theta.size // 2
    right = db[mid:]
    width = 2 * theta[mid + int(np.argmax(right < -3.0103))]
    first_null = int(np.argmax(np.diff(right) > 0))
    return width, right[first_null:].max()


def patch_antenna(freq, er, height):
    """Rectangular microstrip patch (transmission-line model). Returns (width, length, eps_eff) in metres."""
    width = C / (2 * freq) * np.sqrt(2 / (er + 1))
    eff = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 * height / width)
    extension = 0.412 * height * (eff + 0.3) * (width / height + 0.264) / ((eff - 0.258) * (width / height + 0.8))
    return width, C / (2 * freq * np.sqrt(eff)) - 2 * extension, eff


def microstrip_z0(width, height, er):
    """Characteristic impedance (Hammerstad closed form)."""
    u = width / height
    eff = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 / u)
    if u <= 1:
        eff += 0.02 * (er - 1) * (1 - u) ** 2
        return 60 / np.sqrt(eff) * np.log(8 / u + u / 4)
    return 120 * np.pi / (np.sqrt(eff) * (u + 1.393 + 0.667 * np.log(u + 1.444)))


def microstrip_width(z0, height, er):
    """Track width giving the requested impedance, found by bisection."""
    low, high = height * 0.01, height * 40
    if not microstrip_z0(high, height, er) <= z0 <= microstrip_z0(low, height, er):
        raise ValueError(f"{z0} ohm cannot be realised on this substrate")
    for _ in range(80):
        mid = (low + high) / 2
        low, high = (mid, high) if microstrip_z0(mid, height, er) > z0 else (low, mid)
    return (low + high) / 2


def input_impedance(load, z0, length):
    """Impedance seen through a lossless line; length in wavelengths."""
    t = np.tan(2 * np.pi * length)
    return z0 * (load + 1j * z0 * t) / (z0 + 1j * load * t)


def reflection(load, z0=50.0):
    return (load - z0) / (load + z0)


def vswr(load, z0=50.0):
    g = abs(reflection(load, z0))
    return float("inf") if np.isclose(g, 1) else (1 + g) / (1 - g)


def stub_match(load, z0=50.0):
    """Single parallel short-circuited stub. Returns two (distance, stub_length) pairs in wavelengths."""
    if np.isclose(load, z0):
        return []
    r, x = load.real / z0, load.imag / z0
    if r <= 0:
        raise ValueError("load needs a positive resistance")
    if np.isclose(r, 1):
        roots = [-x / 2]
    else:
        root = np.sqrt(r * ((1 - r) ** 2 + x ** 2))
        roots = [(x + root) / (r - 1), (x - root) / (r - 1)]
    solutions = []
    for t in roots:                               # t = tan(beta * d)
        d = (np.arctan(t) / (2 * np.pi)) % 0.5
        susceptance = (1 / input_impedance(load, z0, d)).imag * z0
        stub = (np.arctan2(1, susceptance) / (2 * np.pi)) % 0.5   # -cot(beta l) = -B
        solutions.append((float(d), float(stub)))
    return solutions
