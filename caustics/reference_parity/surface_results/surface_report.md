# Surface parity: independent Ceres implementations

The reference results come from Fast Caustic Design normal_integration.cpp; ours come from SurfaceReconstructionSolver.
Both consume identical recorded vertex/target fixtures. Z sign is normalized to +Z.
A separately reported Z translation removes the nonphysical constant-height gauge; raw RMSE is also preserved.
This is a diagnostic comparison, NOT an automatic parity certification.

- Worst normals RMSE (dimensionless): **0.021412109**
- Worst gauge-adjusted vertex RMSE (nominal units): **0.0129481**

| Case | Pass | Normal RMSE | Geometry RMSE (raw) | Geometry RMSE (Z-adjusted) | Mean Z offset |
|---|---:|---:|---:|---:|---:|
| flat_n12 | 1 | 0 | 0 | 0 | 0 |
| flat_n12 | 2 | 0 | 0 | 0 | 0 |
| flat_n12 | 10 | 0 | 0 | 0 | 0 |
| flat_n20 | 1 | 0 | 0 | 0 | 0 |
| flat_n20 | 2 | 0 | 0 | 0 | 0 |
| flat_n20 | 10 | 0 | 0 | 0 | 0 |
| flat_n32 | 1 | 0 | 0 | 0 | 0 |
| flat_n32 | 2 | 0 | 0 | 0 | 0 |
| flat_n32 | 10 | 0 | 0 | 0 | 0 |
| high_contrast_n12 | 1 | 6.6354e-17 | 0.0010362 | 0.0010361 | 1.3797e-05 |
| high_contrast_n12 | 2 | 0.0015592 | 0.010725 | 0.0010378 | -0.010675 |
| high_contrast_n12 | 10 | 0.0015579 | 0.010719 | 0.0010378 | -0.010669 |
| high_contrast_n20 | 1 | 7.6027e-17 | 0.012948 | 0.012948 | -8.4119e-05 |
| high_contrast_n20 | 2 | 0.0096831 | 0.062138 | 0.012794 | -0.060806 |
| high_contrast_n20 | 10 | 0.0097028 | 0.06245 | 0.012794 | -0.061126 |
| high_contrast_n32 | 1 | 6.9547e-17 | 0.0034073 | 0.0034073 | 1.9024e-06 |
| high_contrast_n32 | 2 | 0.021065 | 0.14052 | 0.0048343 | -0.14043 |
| high_contrast_n32 | 10 | 0.021412 | 0.14358 | 0.0048442 | -0.1435 |
| smooth_n12 | 1 | 4.5898e-18 | 0.00014141 | 0.00014131 | 5.301e-06 |
| smooth_n12 | 2 | 3.7458e-05 | 0.0021254 | 0.00014131 | -0.0021207 |
| smooth_n12 | 10 | 3.7458e-05 | 0.0021254 | 0.00014131 | -0.0021207 |
| smooth_n20 | 1 | 5.357e-17 | 0.0014129 | 0.0014127 | 2.3994e-05 |
| smooth_n20 | 2 | 0.00010511 | 0.006099 | 0.0014112 | -0.0059335 |
| smooth_n20 | 10 | 0.00010507 | 0.0060967 | 0.0014112 | -0.0059311 |
| smooth_n32 | 1 | 5.6631e-17 | 0.00032895 | 0.00032888 | 7.029e-06 |
| smooth_n32 | 2 | 0.00018125 | 0.010717 | 0.00032254 | -0.010712 |
| smooth_n32 | 10 | 0.00018123 | 0.010715 | 0.00032254 | -0.01071 |

## Ceres timing (10 passes combined)

| Case | Our solve total (ms) | Upstream solve total (ms) | Ours / upstream |
|---|---:|---:|---:|
| flat_n12 | 56.548 | 53.452 | 1.058 |
| flat_n20 | 171.57 | 143.24 | 1.198 |
| flat_n32 | 258.37 | 313.71 | 0.8236 |
| high_contrast_n12 | 179.57 | 145.75 | 1.232 |
| high_contrast_n20 | 553.84 | 405.55 | 1.366 |
| high_contrast_n32 | 1467.7 | 1604.7 | 0.9147 |
| smooth_n12 | 87.143 | 194.86 | 0.4472 |
| smooth_n20 | 550.72 | 361.32 | 1.524 |
| smooth_n32 | 1420.2 | 1313.6 | 1.081 |

## Interpretation

- Check `surface_comparison.csv` for **all 10** passes and maximum differences.
- Significant errors at pass 1 indicate differing Ceres residuals, constraints, or solver settings.
- Errors emerging at later passes indicate feedback, normal convention, or Z recentering differences.
- The upstream code uses `max(z_ref)` recentering each pass while our +Z code uses `max(z_ours)`. Under Z reflection these are not equivalent; the per-pass normals can therefore legitimately diverge.
- Solver times (times.csv) are informational; upstream prints verbose iteration logs, so fair runtime benchmarking would require matching logging and repeated runs.
- Thickness/solid geometry are not compared: this is **Step 9**, not export or optical ray tracing.
