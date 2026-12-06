# DengueWatch front end (Streamlit dashboard)

A three-page dashboard. Pick a page in the sidebar.

**Forecast** (`app.py`) asks the DengueWatch API for a week's forecast and shows:

- the forecast week and the week of data it is based on
- the Top 5 alert list (eligible planning areas ranked by predicted probability)
- every eligible area ranked in a bar chart, with the Top 5 highlighted

The forecast page holds no model. Every week the user picks is one call to `GET /predict?target_week=YYYY-MM-DD` on the API in `api/main.py`.

**Hotspot map** (`pages/1_Hotspot_map.py`) runs Jenny's `interactive_map` (`data_engineering/geo_pipeline.py`) for a chosen 2020 week: each residential planning area coloured by dengue case locations, with hover details, plus the week's hotspot list. Reads `data/area_week_2020.csv` and `data/raw/planning_areas.geojson`.

**Fairness audit** (`pages/2_Fairness_audit.py`) runs Shirley's `bias_audit.py` and `compare_model_baseline.py` (`fairness/`) with the settings from her notebook, on the 2018-2019 validation forecasts. It shows how many new hotspots the model and the last-week top-5 rule caught, overall and by URA region, historical dengue burden or estate group, and flags groups that are weak or too small to judge.

The map and audit pages read files in the repo; they do not need the API.

## Run it

From the repository root, with the packages in `requirements.txt` installed:

1. Start the API (either way):
   ```bash
   python -m uvicorn api.main:app --port 8000
   # or: docker build -t denguewatch-api . && docker run --rm -p 8000:8000 denguewatch-api
   ```
2. In a second terminal, start the dashboard:
   ```bash
   streamlit run front-end/app.py
   ```
3. Open http://localhost:8501 and pick a Monday between 23 Mar and 13 Jul 2020.

If the API runs somewhere else (for example the AWS deployment), point the dashboard at it:

```bash
DENGUEWATCH_API_URL=http://<api-host>/predict streamlit run front-end/app.py
```

On Windows (Anaconda Prompt): `set DENGUEWATCH_API_URL=http://<api-host>/predict` before `streamlit run`.

## Tests

`tests/test_frontend.py` runs the dashboard with a fake API answer (no server needed) and checks what the page shows, including the error messages when the API is down or rejects a week. `tests/test_frontend_pages.py` checks the map page (numbers match the data file, hotspot list, every area on the map) and the audit page (headline matches Shirley's results, each group type, flags, error message). Both run with the rest of the suite:

```bash
python -m pytest tests -v
```

Author: Prem Chandran
