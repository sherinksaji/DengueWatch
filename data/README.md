# Data

Everything needed to reproduce the results is in this repository. Only the raw source files, which are needed just to rebuild the two area-week tables, are kept on Google Drive.

## Files

| File | What it is | Rows | Source | Built by |
|---|---|---|---|---|
| `../area_week_sgcharts.csv` | Dengue case locations per planning area per week, 20 May 2013 – 2 Nov 2020 | 35 areas × 315 weeks | SGCharts archive of NEA's weekly dengue-cluster listings (which already carry coordinates), mapped to planning areas and aggregated by `geo_pipeline.py` | Jenny Lam |
| `../area_week_2020.csv` | The same table for 17 Feb – 6 Jul 2020, used for the 2020 test; it takes precedence where the two tables overlap | 35 areas × 21 weeks | Point-level 2020 cases published by Huang et al. (2026), aggregated to planning areas | Jenny Lam |
| `raw/planning_areas.geojson` | Planning-area boundaries (URA Master Plan 2019) | 55 areas | [data.gov.sg](https://data.gov.sg) | Downloaded |
| `regions.csv` | Planning area → URA region | 35 | URA Master Plan 2019 regions; every row is checked against the boundary file by `tests/test_data.py` | Jenny Lam (AI-assisted) |
| `estate_groups.csv` | Planning area → mature / non-mature / mainly private estate, for the bias audit | 35 | HDB town classification in force 2014–2019 | Jenny Lam (AI-assisted); reviewed by Tan Seow Ching, who kept the draft decision on all 7 unclear areas |

The two area-week tables sit at the repository root because every script, the API and the tests read them from there.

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

## Raw listings (not in the repository)

The raw SGCharts locality listings and Huang et al.'s 2020 source file are on Google Drive: [https://drive.google.com/drive/folders/1C2NupxqVrM5hym3vMOX0yKbHNUQWl3Pl?usp=sharing](https://drive.google.com/drive/folders/1C2NupxqVrM5hym3vMOX0yKbHNUQWl3Pl?usp=sharing). As the project brief asks, the raw data is not in the repository; only the aggregated counts above are. The raw listings also contain street addresses.

To rebuild `area_week_sgcharts.csv`, download `sgcharts_weekly.csv` into `data/raw/localities/` (this folder is in `.gitignore`) and run, from the repository root:

```bash
python geo_pipeline.py --localities data/raw/localities/sgcharts_weekly.csv --out results/maps
# writes results/maps/area_week.csv; copy it to area_week_sgcharts.csv at the repository root
```

## Copies elsewhere in the repository

`fairness/data/` holds copies of `area_week_sgcharts.csv`, `regions.csv`, `estate_groups.csv` and `results/predictions_val.csv`, so that Tan Seow Ching's bias audit runs on its own. The files in this folder and at the root are the masters.

## Sources

- NEA dengue-cluster listings, as archived by SGCharts.
- Urban Redevelopment Authority, Master Plan 2019 planning-area boundaries and regions, via data.gov.sg.
- Housing & Development Board, HDB town classification (mature and non-mature estates).
- Huang et al. (2026), dengue hotspot forecasting and spreading network recognition, WWW '26; data from the authors' GitHub repository.
