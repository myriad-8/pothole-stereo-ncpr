"""Severity sensitivity on reports/integrated_predictions.csv: how labels change if thresholds shift +-25%,
and which labels are confident under the measured plane-fit noise. python -m src.evaluation.severity_sensitivity"""
import pandas as pd
from src.geometry.severity import severity_score, severity_with_uncertainty

df = pd.read_csv("reports/integrated_predictions.csv", dtype={"sample_id": str})
ok = df[df.measurement_status == "ok"]
for _, r in ok.iterrows():
    print(r.sample_id, f"depth_p95={r.depth_p95_m*100:.2f} cm area={r.area_m2:.2f} m2")
    for prof in ["depth_only", "depth_area"]:
        by_scale = {s: severity_score(r.depth_p95_m, r.area_m2, prof, s) for s in (0.75, 1.0, 1.25)}
        lab, probs, conf = severity_with_uncertainty(r.depth_p95_m, max(r.surface_fit_error_m, 0.002), prof, r.area_m2)
        print(f"  {prof}: threshold scale -> {by_scale}; with depth noise -> {lab} "
              f"{ {k: round(v,2) for k,v in probs.items()} } confident={conf}")
