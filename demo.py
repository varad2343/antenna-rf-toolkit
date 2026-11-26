"""Print a 2.4 GHz design and plot array patterns."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rf import array_factor, beamwidth_and_sidelobe, microstrip_width, patch_antenna, stub_match

w, length, eff = patch_antenna(2.4e9, 4.4, 1.6e-3)
print(f"2.4 GHz patch on 1.6 mm FR-4: W = {w * 1000:.2f} mm, L = {length * 1000:.2f} mm, eps_eff = {eff:.2f}")
print(f"50 ohm feed track width: {microstrip_width(50, 1.6e-3, 4.4) * 1000:.2f} mm")
for d, stub in stub_match(25 - 40j):
    print(f"stub match for 25-j40 ohm: distance {d:.3f} wavelengths, shorted stub {stub:.3f} wavelengths")

theta = np.linspace(-90, 90, 2001)
plt.figure(figsize=(10, 5))
for label, kwargs in (("uniform", {}), ("Hamming taper", {"weights": np.hamming(16)}), ("steered 30 deg", {"steer_deg": 30})):
    plt.plot(theta, 20 * np.log10(array_factor(theta, 16, **kwargs) + 1e-6), label=label)
for label, weights in (("uniform", None), ("Hamming", np.hamming(16))):
    bw, sll = beamwidth_and_sidelobe(16, weights=weights)
    print(f"16 elements {label}: beamwidth {bw:.2f} deg, peak sidelobe {sll:.1f} dB")
plt.ylim(-60, 2)
plt.xlabel("Angle from broadside (deg)")
plt.ylabel("Array factor (dB)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
Path("docs").mkdir(exist_ok=True)
plt.savefig("docs/array.png", dpi=120)
