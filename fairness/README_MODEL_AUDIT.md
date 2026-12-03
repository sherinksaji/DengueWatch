# DengueWatch bias audit — 2018–2019

This folder contains the executed notebook, input data, audit code, updated 35-area classification, model-versus-baseline comparison, chart and short report.

## Open and rerun

1. Unzip the package and open the `dengue_audit_updated` folder.
2. Open `02_bias_audit.ipynb` in Jupyter.
3. Select **Kernel → Restart & Run All** (wording can vary with the Jupyter version).
4. Results are written to `results/model_audit/`.

If you extract the folder to Downloads and need to install packages on your Mac, use Terminal:

```bash
cd ~/Downloads/dengue_audit_updated
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_bias_audit.txt
python -m pip install notebook
jupyter notebook 02_bias_audit.ipynb
```

Use the actual extracted folder path if it is elsewhere. The notebook automatically uses the project's `.venv` for the audit if available. The notebook can also be copied into an existing project, but it needs the updated `bias_audit.py`, `compare_model_baseline.py` and the data files from this folder alongside it.

## Results to share

- `results/model_audit/comparison_table.csv`: model and baseline counts and recall by group, flags for more than 10 percentage points below overall, and the fewer-than-20 warning.
- `results/model_audit/recall_model_vs_baseline.png`: model and baseline recall on one chart.
- `results/model_audit/comparison_report.md`: short interpretation and method.
- `results/model_audit/comparison_rows.csv`: candidate-level outcomes, model flags, previous-week locality counts, baseline rank and baseline flag.
- `data/area_groups.csv`: all 35 area-to-region and estate labels used by the audit.
- `data/estate_groups.csv`: the final estate labels and notes for the seven unclear draft decisions.

The model caught 64/102 new hotspots (62.7%). The prior-week baseline caught 58/102 (56.9%); both missed the same 28 hotspots. These are descriptive findings. Shared misses do not establish their cause.

## Definitions and mapping

- Every row in `predictions_val.csv` is an eligible candidate. Outcomes are `y_next`, scores are `prob`, and model alerts are the supplied `flag`; there is no 0.5 threshold or extra candidate filter.
- The baseline sorts candidates each week by `n_localities` one week before the target, highest first. It breaks ties alphabetically by planning-area name and alerts five. `n_localities` counts case locations, not individual cases. A zero can be selected if needed to fill five alerts.
- Historical burden uses observations in 2014–2017; outcomes are 2018–2019. The 2020 test year is not evaluated.
- `HDB_MAPPING_MODE` is `provided`. The nine mainly private areas are as specified by the task owner. The other labels follow the supplied draft. These labels classify planning areas for the audit; they do not establish the housing type of every address in an area.
- For this supplied dataset the group with the largest recall shortfall is North-East (4/11); both methods missed the same seven. Because it has fewer than 20 hotspots, it is marked too few to judge. The low-burden group is also more than 10 percentage points below the model's overall recall and too small to judge (18 hotspots).

## Check the calculation

From the extracted folder, after installing the requirements, run:

```bash
python -m unittest -v test_bias_comparison
```

These checks cover the estate parser, alphabetical ties, missing previous-week counts, the nine specified areas, the one-to-one candidate comparison and the reported totals.
