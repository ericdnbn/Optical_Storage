"""Rune Studio: independent optical-quality evaluation (no optimizer dependency).

This is a *provisional comparison index*, not a calibrated perceptual score.
Independent ray-trace metrics should have been produced on matched physical
screens, target arrays, detector grids, ray counts and paired random seeds.

Each correlation is mapped from [-1, 1] to [0, 1] and capture is already [0, 1].
The index is a transparent, range-normalized weighted sum in nominal points.
Five independent highest-ray-count pairs permit an approximate t interval on
paired index changes. The interval is descriptive, not a clinical guarantee.
"""
from __future__ import annotations

import math
from statistics import mean, stdev
from typing import Any

SCORE_VERSION = "rune-detail-v1"
WEIGHTS = {"edge": 0.45, "raw": 0.30, "highpass": 0.15, "capture": 0.10}
# Two-sided 95% Student-t, degrees of freedom 1..30. For more samples,
# the normal 1.96 approximation is enough for this exploratory diagnostic.
T_CRITICAL_95 = [None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447,
                 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
                 2.160, 2.145, 2.131, 2.120, 2.110, 2.101,
                 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
                 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def _unit_corr(v: float) -> float:
    v = float(v)
    if not math.isfinite(v) or not -1.000001 <= v <= 1.000001:
        raise ValueError(f"Invalid correlation: {v}")
    return (max(-1.0, min(1.0, v)) + 1.0) / 2.0


def _unit_capture(v: float) -> float:
    v = float(v)
    if not math.isfinite(v) or not -1e-7 <= v <= 1.0000001:
        raise ValueError(f"Invalid capture fraction: {v}")
    return max(0.0, min(1.0, v))


def normalized_components(metrics: dict[str, Any]) -> dict[str, float]:
    return {"edge": _unit_corr(metrics["edge"]),
            "raw": _unit_corr(metrics["raw"]),
            "highpass": _unit_corr(metrics["highpass"]),
            "capture": _unit_capture(metrics["capture"])}


def optical_index(metrics: dict[str, Any]) -> float:
    """Nominal index in 0..100 when all input correlations are valid."""
    values = normalized_components(metrics)
    return 100.0 * sum(WEIGHTS[k] * values[k] for k in WEIGHTS)


def quality_from_checks(checks: list[dict[str, Any]], minimum_seeds: int = 5) -> dict[str, Any]:
    """Evaluate paired original/candidate traces; preserve every component.

    Means/uncertainty are computed ONLY from distinct seeds at the highest ray
    level, not by treating differently sampled 1M/5M/10M traces as independent.
    A tiny positive gain is reported, never suppressed by an arbitrary +0.002
    correlation threshold. Confidence and mean effect are separate fields.
    """
    if not checks:
        return {"version": SCORE_VERSION, "classification": "not_evaluated",
                "reason": "Independent ray tracing was not performed.",
                "minimum_high_ray_seeds": minimum_seeds, "high_ray_seed_count": 0,
                "weights": WEIGHTS.copy(), "comparison": None}
    high = max(int(x["rays"]) for x in checks)
    high_checks = [x for x in checks if int(x["rays"]) == high]
    seeds = [int(x["seed"]) for x in high_checks]
    if len(seeds) != len(set(seeds)):
        raise ValueError("High-ray comparisons must use distinct paired seeds")
    if len(high_checks) == 0:
        raise ValueError("Missing paired highest-ray comparisons")

    scored = []
    for pair in high_checks:
        a = pair["original"]; b = pair["candidate"]
        original = optical_index(a); candidate = optical_index(b)
        na, nb = normalized_components(a), normalized_components(b)
        scored.append({"seed": int(pair["seed"]),
                       "original_index": original,
                       "candidate_index": candidate,
                       "delta_points": candidate - original,
                       "contributions": {
                           k: 100 * WEIGHTS[k] * (nb[k] - na[k]) for k in WEIGHTS},
                       "raw_deltas": {k: float(b[k])-float(a[k]) for k in WEIGHTS}})

    n = len(scored)
    deltas = [s["delta_points"] for s in scored]
    m = mean(deltas)
    sd = stdev(deltas) if n > 1 else None
    se = sd / math.sqrt(n) if sd is not None else None
    if n >= 2:
        df = n - 1
        critical = T_CRITICAL_95[df] if df < len(T_CRITICAL_95) else 1.96
        ci = [m - critical * se, m + critical * se]
    else:
        ci = None
    enough = n >= minimum_seeds and ci is not None
    if enough and ci[0] > 0:
        cls = "confirmed_improvement"
    elif enough and ci[1] < 0:
        cls = "confirmed_regression"
    elif m > 0:
        cls = "tentative_improvement"
    elif m < 0:
        cls = "tentative_regression"
    else:
        cls = "approximately_equivalent"
    if not enough:
        reason = (f"{n} independent paired highest-ray seeds; at least {minimum_seeds} "
                  "are required for the confidence classification. Effect estimate is provisional.")
    elif cls == 'confirmed_improvement':
        reason = "Paired highest-ray comparisons show a positive 95% t interval for the optical index."
    elif cls == 'confirmed_regression':
        reason = "Paired highest-ray comparisons show a negative 95% t interval for the optical index."
    else:
        reason = "Highest-ray confidence interval includes zero; measured direction is tentative."

    mean_contributions = {k: mean([x["contributions"][k] for x in scored]) for k in WEIGHTS}
    mean_raw = {k: mean([x["raw_deltas"][k] for x in scored]) for k in WEIGHTS}
    by_level = []
    for rays in sorted({int(x["rays"]) for x in checks}):
        at = [x for x in checks if int(x["rays"]) == rays]
        by_level.append({"rays": rays, "seed_count": len(at),
                         "mean_delta_points": mean([optical_index(x["candidate"]) -
                                                      optical_index(x["original"]) for x in at])})
    warnings = []
    if mean_raw['capture'] < -0.015:
        warnings.append('Light capture declined by more than 1.5 percentage points.')
    if any(int(x['rays']) < high and
           (optical_index(x['candidate'])-optical_index(x['original']))*m < 0
           for x in checks):
        warnings.append('A lower-ray comparison disagrees with the highest-ray mean improvement direction.')
    return {
        "version": SCORE_VERSION, "classification": cls, "reason": reason,
        "weights": WEIGHTS.copy(), "normalization": "correlation (r+1)/2; capture fraction unchanged",
        "minimum_high_ray_seeds": minimum_seeds, "high_ray_seed_count": n,
        "high_ray_count": high, "seeds": seeds,
        "comparison": {"original_mean_index": mean([s['original_index'] for s in scored]),
                       "candidate_mean_index": mean([s['candidate_index'] for s in scored]),
                       "mean_delta_points": m, "sample_sd_points": sd,
                       "standard_error_points": se,
                       "approximate_95pct_t_interval_points": ci,
                       "mean_contributions_points": mean_contributions,
                       "mean_raw_deltas": mean_raw,
                       "paired_seeds": scored,
                       "by_ray_count": by_level,
                       "warnings": warnings},
        "interpretation": "Provisional comparative index, not calibrated visual quality;"
                          " assumes fixed detector/target/geometry/illumination and paired ray seeds."
    }


def enrich_refinement_report(report: dict[str, Any]) -> dict[str, Any]:
    """Add Update 2 scores to old reports without rerunning ray tracing.

    Return a shallow copy so original stored provenance/results are unchanged.
    An earlier report with 2 seeds will correctly be marked tentative under
    the new evidence rule even if its historical accepted flag remains True.
    """
    enriched = dict(report)
    if not isinstance(enriched.get('quality'), dict):
        validation = enriched.get('validation') or {}
        enriched['quality'] = quality_from_checks(validation.get('checks') or [])
    return enriched


if __name__ == "__main__":
    import argparse, json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Score an existing Rune Studio refinement.json")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    print(json.dumps(enrich_refinement_report(report)['quality'], indent=2))
