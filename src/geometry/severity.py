"""Severity scoring on top of measure_defect(). All thresholds are ASSUMED design choices (not a standard):
replace PROFILES with thresholds from a cited road-maintenance guideline before claiming validity."""
import math

PROFILES = {
    # depth only (the original rule in surface.py)
    "depth_only": {"depth_m": (0.02, 0.05)},
    # depth + footprint: a shallow but wide defect, or a deep small one, is bumped up one level
    "depth_area": {"depth_m": (0.02, 0.05), "area_m2": (0.1, 0.5)},
}
LEVELS = ["low", "medium", "high"]


def _bin(x, edges):
    return sum(x >= e for e in edges)           # 0, 1, 2


def severity_score(depth_p95_m, area_m2=None, profile="depth_only", scale=1.0):
    """scale multiplies the thresholds (used for sensitivity analysis)."""
    p = PROFILES[profile]
    lvl = _bin(depth_p95_m, [e * scale for e in p["depth_m"]])
    if "area_m2" in p and area_m2 is not None:
        a = _bin(area_m2, [e * scale for e in p["area_m2"]])
        if a == 2 and lvl < 2:
            lvl += 1                              # large footprint bumps up one level
        elif a == 0 and lvl == 2 and depth_p95_m < p["depth_m"][1] * scale * 1.5:
            lvl -= 1                              # small and only just deep: bump down
    return LEVELS[lvl]


def _cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def severity_with_uncertainty(depth_p95_m, sigma_m, profile="depth_only", area_m2=None, n=2001):
    """Propagate depth uncertainty (Gaussian, std sigma_m, e.g. surface_fit_error_m) into class probabilities.
    Returns (label, probs, confident) where confident = top class probability >= 0.8."""
    probs = {k: 0.0 for k in LEVELS}
    sigma = max(sigma_m, 1e-6)
    lo, hi = depth_p95_m - 4 * sigma, depth_p95_m + 4 * sigma
    step = (hi - lo) / (n - 1)
    tot = 0.0
    for i in range(n):
        x = lo + i * step
        w = math.exp(-0.5 * ((x - depth_p95_m) / sigma) ** 2)
        probs[severity_score(max(x, 0.0), area_m2, profile)] += w
        tot += w
    probs = {k: v / tot for k, v in probs.items()}
    label = max(probs, key=probs.get)
    return label, probs, probs[label] >= 0.8
