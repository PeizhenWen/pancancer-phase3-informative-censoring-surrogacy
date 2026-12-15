# Treatment discontinuation, crossover, and the translation of progression-free into overall survival in phase III oncology trials

Analytical scripts, sensitivity analyses, figure-generation routines, and derived summary tables for the study above, using publicly available datasets.

## Contents

### `code/`
- `code/01_download_full_stage1_data.py`
- `code/02_run_meta_epi_pipeline.py`
- `code/03_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/TableS8_EMA_Refused_Withdrawn_Oncology_Audit.csv`
- `results/ctgov_randomized_trials_analytic.csv`
- `results/ema_epar_dispositions.json`
- `results/esmo_fda_ema_regulatory_table.csv`
- `results/master_results.json`
- `results/paired_hr_trials.csv`
- `results/tipping_point_trials_cap100.csv`
- `results/true_ipd_benchmark_results.csv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
