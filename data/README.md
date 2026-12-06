# Data

Everything needed to reproduce the results is in this repository, including the raw source files used to rebuild the two area-week tables (in `data_engineering/data/`).

The notebook `data_engineering/01_data_engineering_pipeline.ipynb` walks through how these files are built, step by step, with the results shown.

## Files

| File | What it is | Rows | Source | Built by |
|---|---|---|---|---|
| `area_week_sgcharts.csv` | Dengue case locations per planning area per week, 20 May 2013 – 2 Nov 2020 | 35 areas × 315 weeks | SGCharts archive of NEA's weekly dengue-cluster listings (which already carry coordinates), mapped to planning areas and aggregated by `geo_pipeline.py` | Jenny Lam |
| `area_week_2020.csv` | The same table for 17 Feb – 6 Jul 2020, used for the 2020 test; it takes precedence where the two tables overlap | 35 areas × 21 weeks | Point-level 2020 cases published by Huang et al. (2026), aggregated to planning areas | Jenny Lam |
| `raw/planning_areas.geojson` | Planning-area boundaries (URA Master Plan 2019) | 55 areas | [data.gov.sg](https://data.gov.sg) | Downloaded |
| `regions.csv` | Planning area → URA region | 35 | URA Master Plan 2019 regions; every row is checked against the boundary file by `tests/test_data.py` | Jenny Lam (AI-assisted) |
| `estate_groups.csv` | Planning area → mature / non-mature / mainly private estate, for the bias audit | 35 | HDB town classification in force 2014–2019 | Jenny Lam (AI-assisted); reviewed by Tan Seow Ching, who kept the draft decision on all 7 unclear areas |

All the data files sit in this `data/` folder; the code that builds and reads them is in `data_engineering/`.

## Columns

**`area_week_sgcharts.csv` and `area_week_2020.csv`**

| Column | Meaning |
|---|---|
| `planning_area` | URA planning area, upper case (e.g. `ANG MO KIO`) |
| `week_start` | Monday of the week, `YYYY-MM-DD` |
| `n_localities` | Number of distinct case locations (streets or blocks) listed in that area that week |
| `hotspot` | 1 if `n_localities` ≥ 3, else 0 |

`regions.csv`: `planning_area`, `region` (Central 17, West 6, North-East 5, East 4, North 3).

`estate_groups.csv`: `planning_area`, `estate_group` (mature 15, non-mature 11, mainly private 9), `hdb_town` (the HDB town the area maps to), `unclear` (`yes` for the 7 judgement calls), `note` (the reason for each judgement call).

The 7 judgement calls are Bukit Timah, Changi, Downtown Core, Novena and Singapore River (mainly private: few or no HDB flats) and Outram and Rochor (mature: sizeable estates in HDB's Central Area town).

## Rules applied to the data

- **Only the 35 residential planning areas** are modelled. The other 20 in the boundary file have almost no residents (e.g. Tuas, Western Water Catchment, Southern Islands) and are left out.
- **Missing weeks stay missing.** The source has no snapshot for 75 calendar weeks; these are kept as missing, never filled with zero.
- **Where the two tables overlap** (595 area-weeks in 2020), `area_week_2020.csv` is used. They differ by 1 location in 3 rows (Kallang, 16–30 March 2020), and no hotspot label changes.

## Raw source files

The raw files are in `data_engineering/data/`, next to the code that reads them. A copy is also on Google Drive: [https://drive.google.com/drive/folders/1C2NupxqVrM5hym3vMOX0yKbHNUQWl3Pl?usp=sharing](https://drive.google.com/drive/folders/1C2NupxqVrM5hym3vMOX0yKbHNUQWl3Pl?usp=sharing).

| File | What it is |
|---|---|
| `sgcharts_weekly.csv` | The SGCharts archive ([outbreak.sgcharts.com](https://outbreak.sgcharts.com/)) of NEA's weekly dengue-cluster listings: one row per listed case location (street or block, with coordinates) per week. The source of `area_week_sgcharts.csv` |
| `dengue_outbreak_Singapore_2020.csv` | Huang et al.'s point-level 2020 case file, as published in their [GitHub repository](https://github.com/lphuang2022/dengue-hotspot-forecasting-and-spreading-network-recognition) |
| `huang2020_for_pipeline.csv` | The same 2020 file converted to the column format `geo_pipeline.py` reads. The source of `area_week_2020.csv` |
| `feature_config.json` | The feature settings shared by training, serving and the tests (not raw data) |

The listings name streets and blocks where cases were reported. These are public NEA cluster listings, not personal data, but only the aggregated area-week counts are used anywhere downstream.

To rebuild the two area-week tables, run from the repository root:

```bash
# area_week_sgcharts.csv, from the SGCharts listings
python data_engineering/geo_pipeline.py --localities data_engineering/data/sgcharts_weekly.csv --out results/maps
# writes results/maps/area_week.csv; copy it to data/area_week_sgcharts.csv

# area_week_2020.csv, from Huang et al.'s 2020 file (columns already renamed to the SGCharts layout)
python data_engineering/geo_pipeline.py --localities data_engineering/data/huang2020_for_pipeline.csv --out results/maps_2020
# writes results/maps_2020/area_week.csv; copy it to data/area_week_2020.csv
```

Rebuilding `area_week_2020.csv` this way reproduces the saved table exactly (735 rows, no differences); 56 case locations fall outside the residential planning areas and are dropped.

## Copies elsewhere in the repository

`fairness/data/` holds copies of `area_week_sgcharts.csv`, `regions.csv`, `estate_groups.csv` and `results/predictions_val.csv`, so that Tan Seow Ching's bias audit runs on its own. It also holds `area_groups.csv`, the file the audit reads its groups from: `regions.csv` and `estate_groups.csv` combined into one table (`planning_area`, `ura_region`, `hdb_estate_type`), with the same values for all 35 areas. The files in this folder are the masters; if one changes, update the copies in `fairness/data/` too.

## Sources

- NEA dengue-cluster listings, as archived by SGCharts: [https://outbreak.sgcharts.com/](https://outbreak.sgcharts.com/).
- Urban Redevelopment Authority, Master Plan 2019 planning-area boundaries and regions, via data.gov.sg.
- Housing & Development Board, HDB town classification (mature and non-mature estates).
- Huang et al. (2026), dengue hotspot forecasting and spreading network recognition, WWW '26; data from the authors' GitHub repository: [https://github.com/lphuang2022/dengue-hotspot-forecasting-and-spreading-network-recognition](https://github.com/lphuang2022/dengue-hotspot-forecasting-and-spreading-network-recognition).
