"""Tool Call Analysis Dashboard.

Upload a CSV of tool-calling test results (or try the built-in sample) and see success,
timeout and failure rates by language, by tool, by hour and as a heatmap.

Run with:  streamlit run streamlit_toolcall.py
"""

import os
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import toolcall_analysis as ta

st.set_page_config(page_title="Tool Call Analysis Dashboard", page_icon="🔧",
                   layout="wide", initial_sidebar_state="expanded")

COLORS = {"Successful": "#28a745", "Timed Out": "#ffc107", "Failed": "#dc3545"}


@st.cache_data(show_spinner=False)
def load_csv(source) -> pd.DataFrame:
    return ta.preprocess(pd.read_csv(source))


@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    return ta.preprocess(ta.sample_data())


def stacked_bars(table: pd.DataFrame, title: str, axis: str) -> go.Figure:
    fig = go.Figure()
    for outcome in ta.OUTCOMES:
        fig.add_trace(go.Bar(name=outcome, x=table.index, y=table[outcome], marker_color=COLORS[outcome]))
    fig.update_layout(title=title, xaxis_title=axis, yaxis_title="Number of tests", barmode="stack")
    return fig


def main():
    st.title("🔧 Tool Call Analysis Dashboard")

    # ---------------------------------------------------------------- data source
    st.sidebar.header("Data source")
    source = st.sidebar.radio("Use", ["Upload a CSV", "File path", "Sample data"], index=0)
    df = None
    try:
        if source == "Upload a CSV":
            uploaded = st.sidebar.file_uploader("Choose a CSV file", type="csv")
            if uploaded is not None:
                df = load_csv(uploaded)
        elif source == "File path":
            path = st.sidebar.text_input("CSV file path", value="sample_data/sample_results.csv")
            if os.path.exists(path):
                df = load_csv(path)
            else:
                st.sidebar.error(f"File not found: {path}")
        else:
            df = load_sample()
            st.sidebar.info("Showing made-up sample results.")
    except Exception as err:
        st.error(f"Could not read the CSV: {err}")
        return

    if df is None:
        st.info("👈 Upload a CSV, enter a file path, or pick **Sample data** to try the dashboard.")
        st.markdown(
            "**Expected columns:** `Tested Language`, `Expected Tool Call`, "
            "`Tool Call Matched` (TRUE/FALSE), `Timed Out` (Yes/No), `Timestamp`. "
            "Other columns are kept and shown in the raw data tab."
        )
        return
    if df.empty:
        st.warning("The file has no rows.")
        return

    # ---------------------------------------------------------------- filters
    st.sidebar.header("🔍 Filters")
    if "Tested Language" in df:
        langs = st.sidebar.multiselect("Languages", sorted(df["Tested Language"].unique()))
        if langs:
            df = df[df["Tested Language"].isin(langs)]
    if "Tool Name" in df:
        tools = st.sidebar.multiselect("Tools", sorted(df["Tool Name"].unique()))
        if tools:
            df = df[df["Tool Name"].isin(tools)]
    if "Date" in df and df["Date"].notna().any():
        dates = df["Date"].dropna()
        picked = st.sidebar.date_input("Date range", value=(dates.min(), dates.max()),
                                       min_value=dates.min(), max_value=dates.max())
        if isinstance(picked, (list, tuple)) and len(picked) == 2:
            df = df[(df["Date"] >= picked[0]) & (df["Date"] <= picked[1])]
    st.sidebar.caption(f"{len(df):,} rows after filters")

    if df.empty:
        st.warning("No rows match these filters.")
        return

    # ---------------------------------------------------------------- summary
    stats = ta.summary(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total tests", f"{stats['total_tests']:,}")
    c2.metric("Success rate", f"{stats['successful_rate']:.1f}%")
    c3.metric("Timeout rate", f"{stats['timed_out_rate']:.1f}%")
    c4.metric("Failure rate", f"{stats['failed_rate']:.1f}%",
              help="Not matched and not timed out")

    tabs = st.tabs(["📈 Overview", "🌍 By language", "🔧 By tool", "🎯 Heatmap", "📋 Raw data"])

    with tabs[0]:
        left, right = st.columns(2)
        with left:
            values = [stats["successful_calls"], stats["timed_out_calls"], stats["failed_calls"]]
            pie = go.Figure(go.Pie(labels=ta.OUTCOMES, values=values,
                                   marker_colors=[COLORS[o] for o in ta.OUTCOMES], hole=0.4))
            pie.update_layout(title="All results")
            st.plotly_chart(pie, use_container_width=True)
        with right:
            if "Hour" in df and df["Hour"].notna().any():
                hourly = df.dropna(subset=["Hour"]).groupby("Hour")["Tool Call Matched"].agg(["mean", "count"])
                line = go.Figure(go.Scatter(x=hourly.index, y=hourly["mean"] * 100, mode="lines+markers",
                                            line=dict(color=COLORS["Successful"], width=3),
                                            customdata=hourly["count"],
                                            hovertemplate="Hour %{x}: %{y:.1f}% (n=%{customdata})"))
                line.update_layout(title="Success rate by hour of day", xaxis_title="Hour",
                                   yaxis_title="Success rate (%)", yaxis_range=[0, 100])
                st.plotly_chart(line, use_container_width=True)
            else:
                st.info("Add a `Timestamp` column to see results by hour.")

    for tab, column, label in [(tabs[1], "Tested Language", "Language"), (tabs[2], "Tool Name", "Tool")]:
        with tab:
            table = ta.breakdown(df, column)
            if table is None:
                st.info(f"No `{column}` column in this file.")
                continue
            st.dataframe(table, use_container_width=True)
            st.download_button(f"📥 Download {label.lower()} table", table.to_csv(),
                               file_name=f"by_{label.lower()}.csv", key=f"dl_{column}")
            st.plotly_chart(stacked_bars(table, f"Results by {label.lower()}", label),
                            use_container_width=True)

    with tabs[3]:
        pivots = ta.success_pivot(df)
        if pivots is None:
            st.info("The heatmap needs both language and tool columns.")
        else:
            rate, count = pivots
            heat = go.Figure(go.Heatmap(z=rate.values, x=rate.columns, y=rate.index, zmin=0, zmax=100,
                                        colorscale="RdYlGn", text=count.values,
                                        texttemplate="%{z:.0f}%<br>n=%{text}",
                                        colorbar=dict(title="Success %")))
            heat.update_layout(title="Success rate by tool and language", height=max(400, len(rate) * 50))
            st.plotly_chart(heat, use_container_width=True)

    with tabs[4]:
        st.dataframe(df, use_container_width=True)
        st.download_button("📥 Download filtered data", df.to_csv(index=False),
                           file_name=f"filtered_tool_results_{datetime.now():%Y%m%d_%H%M%S}.csv",
                           mime="text/csv")


if __name__ == "__main__":
    main()
