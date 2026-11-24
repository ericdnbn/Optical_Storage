#!/usr/bin/env python3
"""V4 entry point. Benchmark defaults to historical square-raster geometry.

To resume old completed portrait V3 geometry, use --portrait-comparison
--reuse-otfree-dir <old_output>/v3_ot_free and a new output directory.
"""
from experiments.ot_free_xyz.benchmark_v3 import main
if __name__=='__main__':main()
