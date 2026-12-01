"""Example 3 - custom surrogate-driven laminate optimisation with CLT verification.

    python examples/03_optimize_custom.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laminate_surrogate.materials import get_material  # noqa: E402
from laminate_surrogate.optimization import (NSGA2, DesignProblem, NSGA2Config,  # noqa: E402
                                             surrogate_evaluator, verify_designs)
from laminate_surrogate.training import Surrogate  # noqa: E402

# e.g. a Formula Student floor panel: mostly longitudinal load with some shear
problem = DesignProblem(
    material=get_material("T300/5208"),
    N=[600.0, 0.0, 200.0],
    allowed_angles=[0, 30, -30, 45, -45, 90],
    max_plies=20, max_thickness=2.5, max_displacement=3.0, min_safety_factor=1.5,
    stiffness_metric="A11",
    # Balanced laminates (A16 = A26 = 0) are standard practice and keep the optimiser
    # out of strongly coupled layups, where the surrogates are least accurate.
    balanced=True,
)
best = (ROOT / "results" / "best_model.txt")
arch = best.read_text().strip() if best.exists() else "physics"
sur = Surrogate.load(ROOT / "models" / f"{arch}.pt")
print(f"surrogate: {arch}")
res = NSGA2(problem, surrogate_evaluator(sur), NSGA2Config(pop_size=100, generations=80)).run()
ver = verify_designs(problem, res)
if ver.empty:
    print("No design satisfies the constraints according to the surrogate; relax them.")
else:
    print(f"{int(ver['feasible_clt'].sum())}/{len(ver)} Pareto designs are feasible per CLT")
    print(ver[["stacking", "weight_kg_m2", "failure_load_surrogate", "failure_load_clt",
               "safety_factor_clt", "feasible_clt"]].head(10).round(3).to_string())
