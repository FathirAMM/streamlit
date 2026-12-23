# 🔧 Tool Call Analysis Dashboard

A Streamlit dashboard for checking how well an AI agent picks the right **tool call**.
Load a CSV of test results and see success, timeout and failure rates by language, by tool,
by hour of day and as a tool × language heatmap.

## Try it

```bash
git clone https://github.com/FathirAMM/streamlit.git
cd streamlit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_toolcall.py
```

Pick **Sample data** in the sidebar to explore with made-up results, or upload your own CSV.

## CSV format

| Column | Example | Notes |
|---|---|---|
| `Tested Language` | `Arabic` | Language of the test prompt |
| `Expected Tool Call` | `my_device_tool_page_set_alarm` | A shared prefix like `my_device_tool_page_` is removed automatically for display |
| `Tool Call Matched` | `TRUE` | Accepts TRUE/true/Yes/1 and their opposites |
| `Timed Out` | `No` | Same |
| `Timestamp` | `2025-08-19 09:30` | Optional. Enables the hourly chart and the date filter |

Each row gets exactly one outcome: **Timed Out** if it timed out, otherwise **Successful**
if the tool matched, otherwise **Failed**. So the three rates always add up to 100%.

See `sample_data/sample_results.csv` for a full example.

## Features

- Filter by several languages, tools and a date range
- Summary metrics and a donut chart
- Stacked bars and downloadable tables per language and per tool
- Heatmap with the number of tests in each cell
- Raw data view with CSV download

## Project layout

```
streamlit_toolcall.py   Streamlit UI
toolcall_analysis.py    Cleaning, outcomes, summaries, sample data (tested)
sample_data/            Example CSV
tests/                  Offline unit tests
```

## Run the tests

```bash
python -m unittest discover -s tests -v
```
