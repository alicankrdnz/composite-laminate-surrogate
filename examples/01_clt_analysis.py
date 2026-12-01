"""Example 1 - numerical CLT + failure analysis of a single laminate (no ML).

    python examples/01_clt_analysis.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from laminate_surrogate import analyze_laminate, get_material, symmetric  # noqa: E402
from laminate_surrogate.failure import CRITERIA  # noqa: E402

np.set_printoptions(precision=1, suppress=True, linewidth=120)

lam = symmetric([0, 45, -45, 90], get_material("IM7/8552"))
N = [600.0, 150.0, 80.0]  # Nx, Ny, Nxy [N/mm]
r = analyze_laminate(lam, N, criterion="tsai_wu")

print(f"Laminate {lam.stacking_string()}  h = {lam.thickness:.3f} mm  "
      f"areal mass = {lam.areal_mass:.3f} kg/m^2")
print("A [N/mm]\n", r["A"], "\nB [N]\n", r["B"], "\nD [N mm]\n", r["D"])
print(f"Ex = {r['Ex']:.0f} MPa, Ey = {r['Ey']:.0f} MPa, Gxy = {r['Gxy']:.0f} MPa, "
      f"nuxy = {r['nuxy']:.3f}")
print("mid-plane strains [ex, ey, gxy]:", np.array2string(r["eps0"], formatter={"float": "{:.3e}".format}))
print("\nply  angle   sigma1   sigma2    tau12   TW-FI   TW-R")
for k, a in enumerate(lam.angles):
    s = r["ply_stress_local"][k]
    print(f"{k:3d} {a:+6.0f} {s[0]:8.1f} {s[1]:8.1f} {s[2]:8.1f} "
          f"{r['tsai_wu_ply_fi'][k]:7.3f} {r['tsai_wu_ply_R'][k]:6.3f}")
print("\ncriterion     max FI   safety factor   critical ply   mode")
for c in CRITERIA:
    print(f"{c:12s} {r[c + '_fi_max']:7.3f} {r[c + '_R_min']:12.3f} {r[c + '_critical_ply']:12d}"
          f"   {r[c + '_critical_mode']}")
print(f"\nFirst-ply failure load : {r['fpf_load']:.1f} N/mm (load factor {r['fpf_load_factor']:.3f})")
print(f"Last-ply failure load  : {r['lpf_load']:.1f} N/mm (ply-discount progressive analysis)")
for e in r["progressive_events"]:
    print(f"   lambda = {e['load_factor']:.3f}: plies {e['plies']} failed ({', '.join(e['modes'])})")
