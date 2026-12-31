# Rprop and weighted analyses

The scripts are the versions that produced the submitted results and are unchanged. They were run in this order:

1. `analysis_revised_propagation_v2.py`: Rprop and Rcross, with 500 bootstrap resamples of the 2015-2016 sample
2. `analysis_weighted_sensitivity.py`: examination-weighted sensitivity analysis

Input and output folders are fixed near the top of each script: `/mnt/data/nhanes_phase123_final` (Phase 1-3 outputs) and `/mnt/data/nhanes_phase4_v2` (outputs). Edit these paths for your system.

The Phase 1-3 outputs come from `analysis/phase123_component_eligible.py` on the branch `phase123-run-20260820`, which includes the SAS XPORT zero correction and the component-eligibility correction. `analysis/phase123.py` alone does not include them.

`protocol_amendment_v2_propagation_estimand.json` and `CHANGELOG_V2.md` record the change of estimand, which was made after the original results had been seen.
