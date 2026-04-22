# DV Assignment: Iran Conflict Financial Dashboard

Interactive Streamlit dashboard for financial, conflict, and environmental trend analysis using historical CSV data and optional live market data.

## Project Files

- `app.py`: Main Streamlit dashboard app
- `iran_conflict_financial_complete_2026.csv`: Input dataset
- `requirements.txt`: Python dependencies for local run and cloud deploy

## Run Locally

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
python -m streamlit run app.py
```

4. Open the local URL shown in terminal (usually `http://localhost:8501`).

## Deploy On Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Go to Streamlit Community Cloud: `https://share.streamlit.io/`
3. Click **New app**.
4. Choose:
   - Repository: your GitHub repo
   - Branch: your deploy branch (for example `main`)
   - Main file path: `app.py`
5. Click **Deploy**.

### Notes

- `requirements.txt` includes all libraries needed by `app.py`.
- If the app has trouble reaching live market APIs in cloud runtime, it will automatically fall back to historical CSV mode.
