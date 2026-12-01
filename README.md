# Antenna and RF Design Toolkit

![antenna-rf-toolkit technical overview](docs/figure.jpg)

**Job profile: RF / antenna engineer**

- Uniform linear arrays: pattern, steering, tapering, beamwidth and sidelobe level
- Rectangular microstrip patch design (transmission-line model)
- Microstrip impedance and track-width synthesis
- Transmission lines: input impedance, VSWR, single shorted-stub matching

![array](docs/array.png)

Checked against textbook values, including Balanis example 14.1 for a 10 GHz patch and the -13.15 dB sidelobe of a 16-element uniform array.

```bash
pip install -r requirements.txt
python -m pytest
python demo.py
```
Status: closed-form design equations. No full-wave simulation or measurement.
