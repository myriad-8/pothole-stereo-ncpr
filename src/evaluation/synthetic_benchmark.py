"""Synthetic depth-accuracy benchmark for the plane-relative measurement (no GPU / datasets needed).
Sweeps true pothole depth x depth-noise (a proxy for stereo error) and reports depth error, status rates and
severity accuracy. Run: python -m src.evaluation.synthetic_benchmark  -> reports/synthetic_depth_benchmark.csv
NOTE: Gaussian i.i.d. noise is optimistic; real stereo error is spatially correlated. This isolates the
geometry stage only and does NOT validate the stereo network."""
import numpy as np, pandas as pd, cv2
from src.geometry.surface import measure_defect, severity_from_depth

H, W = 540, 960
K = np.array([[750., 0, 480.], [0, 750., 270.], [0, 0, 1]]); CAM_H = 1.5
TRUE_DEPTHS = [0.01, 0.02, 0.03, 0.04, 0.06, 0.08]
NOISES = [0.005, 0.02]              # i.i.d. per-pixel noise (m)
CORR = [0.0, 0.01, 0.03, 0.1]       # amplitude (m) of spatially correlated depth error, ~60 px correlation length
DENSITY, REPS = 0.3, 5


def scene(true_depth, sigma, corr, seed):
    u, v = np.meshgrid(np.arange(W), np.arange(H)); ry = (v - K[1, 2]) / K[1, 1]
    depth = np.zeros((H, W)); ok = ry > 0.03; depth[ok] = CAM_H / ry[ok]
    mask = np.zeros((H, W), bool); mask[350:400, 440:540] = True
    depth[mask] = (CAM_H + true_depth) / ry[mask]
    rng = np.random.default_rng(seed)
    keep = rng.random((H, W)) < DENSITY
    if corr > 0:                                   # smooth error field (what real stereo mismatches look like)
        f = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 60)
        depth = depth + corr * f / f.std()
    return np.where(keep, depth + rng.normal(0, sigma, (H, W)), 0), mask


rows = []
for td in TRUE_DEPTHS:
    for s in NOISES:
      for c in CORR:
        for r in range(REPS):
            d, m = scene(td, s, c, r)
            o = measure_defect(d, m, K)
            rows.append(dict(true_depth_m=td, noise_m=s, corr_m=c, rep=r, status=o["measurement_status"],
                             est_depth_m=o["depth_p95_m"], sev=o["severity"], true_sev=severity_from_depth(td)))
df = pd.DataFrame(rows)
df["err_m"] = df.est_depth_m - df.true_depth_m
g = df.groupby(["true_depth_m", "noise_m", "corr_m"]).agg(
    ok_rate=("status", lambda x: (x == "ok").mean()),
    unc_rate=("status", lambda x: (x == "uncertain").mean()),
    unavail_rate=("status", lambda x: (x == "unavailable").mean()),
    bias_m=("err_m", "mean"), mae_m=("err_m", lambda x: x.abs().mean()),
    sev_correct=("sev", lambda x: np.nan)).reset_index()
g["sev_correct"] = [ (df[(df.true_depth_m == a) & (df.noise_m == b) & (df.corr_m == c_) & (df.status == "ok")]
                      .pipe(lambda t: (t.sev == t.true_sev).mean() if len(t) else np.nan))
                     for a, b, c_ in zip(g.true_depth_m, g.noise_m, g.corr_m)]
if __name__ == "__main__":
    import os; os.makedirs("reports", exist_ok=True)
    g.round(4).to_csv("reports/synthetic_depth_benchmark.csv", index=False)
    print(g.round(3).to_string(index=False))
