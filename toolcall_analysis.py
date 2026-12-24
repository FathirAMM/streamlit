"""Data logic for the Tool Call Analysis Dashboard (no Streamlit here, so it is testable).

Expected CSV columns (extra columns are kept):
    Tested Language, Expected Tool Call, Tool Call Matched, Timed Out, Timestamp
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

TRUE_WORDS = {"true", "yes", "y", "1", "t", "matched", "pass", "passed"}
FALSE_WORDS = {"false", "no", "n", "0", "f", "", "nan", "none", "fail", "failed"}

OUTCOMES = ["Successful", "Timed Out", "Failed"]


def to_bool(series: pd.Series) -> pd.Series:
    """Turn TRUE/True/true/Yes/1 (and their opposites) into real booleans. Unknown -> False.

    The old code only understood 'TRUE'/'FALSE' and 'Yes'/'No' exactly, so values like
    'true' or 'yes ' were silently counted as failures.
    """
    def convert(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
            return bool(value)
        text = str(value).strip().lower()
        if text in TRUE_WORDS:
            return True
        return False

    return series.map(convert).astype(bool)


def common_prefix(names) -> str:
    """Longest shared prefix ending in '_' (e.g. 'my_device_tool_page_'), or ''."""
    names = [str(n) for n in names if isinstance(n, str) and n]
    if len(names) < 2:
        return ""
    prefix = os.path.commonprefix(names)
    cut = prefix.rfind("_")
    return prefix[: cut + 1] if cut >= 0 else ""


def pretty_tool_name(name: str, prefix: str = "") -> str:
    if not isinstance(name, str) or not name:
        return "Unknown"
    if prefix and name.startswith(prefix) and len(name) > len(prefix):
        name = name[len(prefix):]
    return name.replace("_", " ").strip().title() or "Unknown"


def preprocess(df: pd.DataFrame, strip_prefix: Optional[str] = None) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    for col in ("Tested Language", "Expected Tool Call"):
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    df["Tool Call Matched"] = to_bool(df["Tool Call Matched"]) if "Tool Call Matched" in df else False
    df["Timed Out"] = to_bool(df["Timed Out"]) if "Timed Out" in df else False

    # One clear outcome per row. A timed-out call is never counted as a success,
    # so the three rates always add up to 100%.
    df["Outcome"] = np.select(
        [df["Timed Out"], df["Tool Call Matched"]], ["Timed Out", "Successful"], default="Failed"
    )

    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df["Hour"] = df["Timestamp"].dt.hour
        df["Date"] = df["Timestamp"].dt.date

    if "Expected Tool Call" in df.columns:
        prefix = common_prefix(df["Expected Tool Call"].unique()) if strip_prefix is None else strip_prefix
        df["Tool Name"] = df["Expected Tool Call"].map(lambda n: pretty_tool_name(n, prefix))
    return df


def summary(df: pd.DataFrame) -> dict:
    total = len(df)
    counts = df["Outcome"].value_counts() if total else pd.Series(dtype=int)
    out = {"total_tests": total}
    for name, key in [("Successful", "successful"), ("Timed Out", "timed_out"), ("Failed", "failed")]:
        n = int(counts.get(name, 0))
        out[f"{key}_calls"] = n
        out[f"{key}_rate"] = (n / total * 100) if total else 0.0
    return out


def breakdown(df: pd.DataFrame, by: str) -> Optional[pd.DataFrame]:
    """Counts and rates of each outcome per value of `by`, best success rate first."""
    if by not in df.columns or df.empty:
        return None
    table = pd.crosstab(df[by], df["Outcome"]).reindex(columns=OUTCOMES, fill_value=0)
    table.insert(0, "Total Tests", table.sum(axis=1))
    table["Success Rate (%)"] = (table["Successful"] / table["Total Tests"] * 100).round(1)
    table["Timeout Rate (%)"] = (table["Timed Out"] / table["Total Tests"] * 100).round(1)
    return table.sort_values(["Success Rate (%)", "Total Tests"], ascending=[False, False])


def success_pivot(df: pd.DataFrame):
    """(success rate %, count) tables of Tool Name x Tested Language, or None."""
    if not {"Tool Name", "Tested Language"} <= set(df.columns) or df.empty:
        return None
    rate = df.pivot_table(values="Tool Call Matched", index="Tool Name",
                          columns="Tested Language", aggfunc="mean") * 100
    count = df.pivot_table(values="Tool Call Matched", index="Tool Name",
                           columns="Tested Language", aggfunc="count")
    return rate, count


def sample_data(rows: int = 300, seed: int = 7) -> pd.DataFrame:
    """Made-up results so the dashboard can be tried without a real CSV."""
    rng = np.random.default_rng(seed)
    langs = ["English", "Arabic", "Spanish", "Hindi", "Chinese"]
    tools = ["demo_tool_get_weather", "demo_tool_set_alarm", "demo_tool_send_message",
             "demo_tool_play_music", "demo_tool_open_camera"]
    lang = rng.choice(langs, rows)
    tool = rng.choice(tools, rows)
    base = {"English": 0.9, "Spanish": 0.82, "Arabic": 0.74, "Hindi": 0.7, "Chinese": 0.68}
    p = np.array([base[l] for l in lang])
    timed_out = rng.random(rows) < 0.06
    matched = (rng.random(rows) < p) & ~timed_out
    start = pd.Timestamp("2025-08-19 08:00")
    ts = start + pd.to_timedelta(rng.integers(0, 3 * 24 * 60, rows), unit="m")
    return pd.DataFrame({
        "Timestamp": ts.astype(str), "Tested Language": lang, "Expected Tool Call": tool,
        "Tool Call Matched": np.where(matched, "TRUE", "FALSE"),
        "Timed Out": np.where(timed_out, "Yes", "No"),
    })
