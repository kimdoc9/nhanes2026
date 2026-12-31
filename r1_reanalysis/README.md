# Reanalysis for the first revision

`rule_lock.json` holds the decision rule, which was set after peer review and before the replication-cycle bootstrap was run. It is not a prespecified rule. `reanalysis.py` stops if the file differs from the locked version.

Create `input/` beside the scripts with:

- from Phase 1-3: `analysis_ready_2015_2016.csv`, `analysis_ready_2017_2018.csv`, `node_metrics_{derivation,validation}.csv`, `J_{derivation,validation}.npy`, `h_{derivation,validation}.npy`
- from `propagation_v2/analysis_revised_propagation_v2.py`: `bootstrap_R_prop_replicates.csv`
- a copy of `rule_lock.json`

Then run:

    pip install -r requirements.txt matplotlib
    python reanalysis.py
    python make_figures.py figures --png

Participant-level files are not included here; the source data are public NHANES files. `orx_run.py` is a stand-in for a progress reporter used in the original run and does not affect results.
