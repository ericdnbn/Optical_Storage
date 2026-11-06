# Rune Studio — Update 2 test-compatibility hotfix

This zip changes **one test file only**: `tests/test_refinement_v2.py`.
It does not modify the optimizer, scoring algorithm, web UI, API, stored meshes, or result files.

## Why the previous test failed

The v2 test came from the previous release and assumed a positive result from **two** independent 10-million-ray seeds was automatically `accepted=True`. In Update 2, confirmation requires **five** independent highest-ray seed pairs with a positive 95% t-interval; positive evidence from only two is now `tentative_improvement`, not `confirmed_improvement`. `evaluate_convergence()` sets `accepted` only for `confirmed_improvement`.

The regression test had not been updated when the acceptance policy changed. The production scorer was acting according to the documented Update 2 policy.

## Install from caustics repository root

```bash
cd ~/Documents/Optical_Storage/caustics
cp tests/test_refinement_v2.py tests/test_refinement_v2.py.pre_update2_hotfix
unzip -o ~/Downloads/rune_studio_update2_test_hotfix.zip -d .
python -m unittest discover -s tests -p 'test_refinement*.py' -v
```

No API/Vite restart is required: this changes tests only.

## What the corrected test checks

- Two independent highest-ray seeds with positive improvement: tentative; not promoted.
- Five independent highest-ray seeds with consistent positive improvement: confirmed; promoted.
- Five highest-ray seeds with mixed positive/negative findings and a confidence interval containing zero: tentative; not promoted.

The mocks used in this test do not perform 10-million-ray simulations.

## Test run

Reconstructed Update 2 sources plus previous test dependencies: `Ran 18 tests ... OK` in the development container. Runtime and environment-specific checks on your Mac are still recommended.
