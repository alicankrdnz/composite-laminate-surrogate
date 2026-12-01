"""Example 2 - predict with a trained surrogate and verify against CLT.

Requires trained weights in models/ (python scripts/run_pipeline.py).

    python examples/02_surrogate_prediction.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laminate_surrogate import analyze_laminate, get_material, symmetric  # noqa: E402
from laminate_surrogate.training import Surrogate, design_frame  # noqa: E402

sur = Surrogate.load(ROOT / "models" / "cnn.pt")
designs = [
    symmetric([0, 45, -45, 90, 0, 0], get_material("IM7/8552")),
    symmetric([45, -45, 0, 0, 90], get_material("T300/5208")),
    symmetric([0, 90, 30, -30], get_material("E-glass/epoxy")),
]
N = [500.0, 100.0, 60.0]
pred = sur.predict(design_frame(designs, N))
print(f"{'laminate':28s} {'quantity':16s} {'surrogate':>12s} {'CLT (truth)':>12s} {'error %':>8s}")
for i, lam in enumerate(designs):
    ref = analyze_laminate(lam, N)
    for k in ("safety_factor", "fpf_load", "lpf_load", "fi_max", "max_displacement"):
        p, t = float(pred[k][i]), float(ref[k])
        print(f"{lam.stacking_string():28s} {k:16s} {p:12.4g} {t:12.4g} {100 * (p - t) / abs(t):8.2f}")
    print()
print("Surrogate values are estimates; the CLT column is the numerical ground truth.")
