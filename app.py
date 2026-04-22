import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import requests
import yfinance as yf

st.set_page_config(page_title="Conflict Financial Dashboard", layout="wide")

YAHOO_CHART_API = "https://query1.finance.yahoo.com/v8/finance/chart"


@st.cache_data
def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    numeric_cols = [
        "Daily_Attacks",
        "Fatalities",
        "Tanker_Transit_Calls",
        "ME_Prodn_Cuts_MMbd",
        "Inflation_Pressure_Idx",
        "Plastics_Price_Ann_Chg",
        "Estimated_CO2_Tonnes",
        "Conflict_Intensity_Index",
        "Oil_Shock_Indicator",
        "Market_Volatility_Measure",
        "Environmental_Impact_Score",
        "Brent_Oil_Close",
        "Gold_Close",
        "SP500_Stock_Close",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("Date").reset_index(drop=True)
    return df


@st.cache_data(ttl=300)
def fetch_live_market_data(period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    ticker_map = {
        "Brent_Oil_Close": "BZ=F",
        "Gold_Close": "GC=F",
        "SP500_Stock_Close": "^GSPC",
    }

    def _fetch_from_yahoo_http(symbol: str) -> pd.DataFrame:
        url = f"{YAHOO_CHART_API}/{symbol}"
        params = {"range": period, "interval": interval}
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()

        result = payload.get("chart", {}).get("result")
        if not result:
            return pd.DataFrame()

        result = result[0]
        timestamps = result.get("timestamp", [])
        indicators = result.get("indicators", {}).get("quote", [{}])[0]
        closes = indicators.get("close", [])
        if not timestamps or not closes:
            return pd.DataFrame()

        close_df = pd.DataFrame({"Date": pd.to_datetime(timestamps, unit="s", utc=True), "Close": closes})
        close_df["Date"] = close_df["Date"].dt.tz_localize(None).dt.normalize()
        close_df = close_df.dropna(subset=["Close"])
        return close_df

    series_frames = []
    for col_name, ticker in ticker_map.items():
        close_df = pd.DataFrame()

        try:
            close_df = _fetch_from_yahoo_http(ticker)
        except requests.RequestException:
            close_df = pd.DataFrame()

        # Fallback keeps the dashboard resilient if Yahoo HTTP is temporarily blocked.
        if close_df.empty:
            data = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
            if not data.empty and "Close" in data:
                close_series = data["Close"]
                if isinstance(close_series, pd.DataFrame):
                    close_series = close_series.iloc[:, 0]

                close_df = close_series.rename("Close").to_frame().reset_index()
                close_df["Date"] = pd.to_datetime(close_df["Date"]).dt.tz_localize(None).dt.normalize()

        if close_df.empty:
            continue

        close_df = close_df.rename(columns={"Close": col_name})[["Date", col_name]]
        series_frames.append(close_df.set_index("Date"))

    if not series_frames:
        return pd.DataFrame()

    merged_live = pd.concat(series_frames, axis=1).sort_index().reset_index()
    return merged_live


def merge_live_market_data(base_df: pd.DataFrame, live_df: pd.DataFrame) -> pd.DataFrame:
    if live_df.empty:
        return base_df

    merged = base_df.copy()
    merged["Date"] = pd.to_datetime(merged["Date"]).dt.normalize()

    live = live_df.copy()
    live["Date"] = pd.to_datetime(live["Date"]).dt.normalize()

    merged = merged.set_index("Date")
    live = live.set_index("Date")

    live_cols = ["Brent_Oil_Close", "Gold_Close", "SP500_Stock_Close"]
    for col in live_cols:
        if col not in merged.columns:
            merged[col] = np.nan

    # Outer-join style update avoids KeyError when live data has new dates not present in CSV.
    merged = merged.combine_first(live)
    for col in live_cols:
        if col in live.columns:
            merged[col] = live[col].combine_first(merged[col])

    merged = merged.reset_index().sort_values("Date")
    merged = merged.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    if "Brent_Oil_Close" in merged.columns:
        merged["Oil_Shock_Indicator"] = merged["Brent_Oil_Close"].pct_change() * 100

    return merged


def make_event_table(df: pd.DataFrame) -> pd.DataFrame:
    events = []

    # Airstrikes proxy: top daily attacks days
    top_attack_rows = df.nlargest(3, "Daily_Attacks")["Date"].sort_values().tolist()
    for d in top_attack_rows:
        events.append({"Date": d, "Event": "Airstrikes", "Color": "crimson"})

    # Oil facility attacks proxy: strongest positive day-over-day oil shock moves
    oil_jump = df["Oil_Shock_Indicator"].diff()
    jump_idx = oil_jump.nlargest(2).index
    for idx in jump_idx:
        if pd.notna(df.loc[idx, "Date"]):
            events.append({"Date": df.loc[idx, "Date"], "Event": "Oil facility attack", "Color": "darkorange"})

    # Strait closure proxy: first day of zero tanker calls
    zero_calls = df[df["Tanker_Transit_Calls"] == 0]
    if not zero_calls.empty:
        events.append(
            {
                "Date": zero_calls.iloc[0]["Date"],
                "Event": "Strait closure",
                "Color": "black",
            }
        )

    event_df = pd.DataFrame(events).drop_duplicates(subset=["Date", "Event"])
    return event_df.sort_values("Date") if not event_df.empty else event_df


def add_event_annotations(fig: go.Figure, event_df: pd.DataFrame, y_ref: float) -> go.Figure:
    if event_df.empty:
        return fig

    for _, row in event_df.iterrows():
        fig.add_vline(x=row["Date"], line_width=1, line_dash="dash", line_color=row["Color"])
        fig.add_annotation(
            x=row["Date"],
            y=y_ref,
            text=row["Event"],
            showarrow=True,
            arrowhead=2,
            ax=30,
            ay=-35,
            bgcolor="rgba(255,255,255,0.7)",
            bordercolor=row["Color"],
        )
    return fig


def compute_lag_corr(base: pd.DataFrame, x_col: str, y_col: str, max_lag: int = 15) -> pd.DataFrame:
    rows = []
    for lag in range(0, max_lag + 1):
        corr = base[x_col].shift(lag).corr(base[y_col])
        rows.append({"Lag_Days": lag, "Correlation": corr})
    return pd.DataFrame(rows)


def build_geo_layers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    latest = df.iloc[-1]

    conflict_points = pd.DataFrame(
        {
            "Zone": ["Tehran", "Khuzestan", "Bushehr", "Hormozgan", "Kermanshah"],
            "lat": [35.6892, 31.3273, 28.9234, 27.1387, 34.3142],
            "lon": [51.3890, 48.6706, 50.8203, 56.2666, 47.0650],
            "Intensity": [
                latest["Conflict_Intensity_Index"] * 0.7,
                latest["Conflict_Intensity_Index"] * 1.1,
                latest["Conflict_Intensity_Index"] * 0.9,
                latest["Conflict_Intensity_Index"] * 1.2,
                latest["Conflict_Intensity_Index"] * 0.8,
            ],
        }
    )

    route_points = pd.DataFrame(
        {
            "Route": ["Basra", "Kuwait", "Strait of Hormuz", "Gulf of Oman", "Arabian Sea"],
            "lat": [30.50, 29.35, 26.56, 24.35, 20.00],
            "lon": [47.81, 48.00, 56.25, 58.50, 63.00],
        }
    )

    pollution_points = pd.DataFrame(
        {
            "Hotspot": ["Kharg Island", "Bandar Abbas", "Asaluyeh", "Ahvaz"],
            "lat": [29.24, 27.19, 27.48, 31.32],
            "lon": [50.32, 56.28, 52.61, 48.67],
            "CO2_Proxy": [
                latest["Estimated_CO2_Tonnes"] * 0.33,
                latest["Estimated_CO2_Tonnes"] * 0.25,
                latest["Estimated_CO2_Tonnes"] * 0.22,
                latest["Estimated_CO2_Tonnes"] * 0.20,
            ],
        }
    )

    return conflict_points, route_points, pollution_points


def main() -> None:
    st.title("Iran Conflict Financial Dashboard")
    st.caption("Time-series, correlation, geospatial, event impact, and lag analysis")

    df = load_data("iran_conflict_financial_complete_2026.csv")
    live_data_enabled = False
    live_data_status = "Historical CSV data"
    live_data_provider = "None"
    live_points = 0

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    with st.sidebar:
        st.subheader("Data Source")
        st.caption(f"Live API endpoint: {YAHOO_CHART_API}/{{symbol}}")
        use_live_market_data = st.toggle("Use live market API", value=True)
        if st.button("Refresh live API data"):
            fetch_live_market_data.clear()

        st.header("Filters")
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
        else:
            start_date, end_date = min_date, max_date

        lag_min = st.slider("Lag min (days)", 0, 15, 3)
        lag_max = st.slider("Lag max (days)", 0, 20, 5)
        if lag_min > lag_max:
            lag_min, lag_max = lag_max, lag_min

        metric_options = [
            "Brent_Oil_Close",
            "SP500_Stock_Close",
            "Gold_Close",
            "Conflict_Intensity_Index",
            "Daily_Attacks",
            "Inflation_Pressure_Idx",
            "Estimated_CO2_Tonnes",
            "Market_Volatility_Measure",
            "Environmental_Impact_Score",
        ]
        selected_metrics = st.multiselect(
            "Metrics for Trend Explorer",
            options=metric_options,
            default=["Brent_Oil_Close", "SP500_Stock_Close", "Conflict_Intensity_Index"],
        )
        rolling_window = st.slider("Smoothing Window (days)", 1, 14, 3)
        normalize_series = st.toggle("Normalize selected metrics (0-1)", value=False)
        show_event_overlays = st.toggle("Overlay event markers", value=True)

    if use_live_market_data:
        try:
            live_df = fetch_live_market_data(period="1y", interval="1d")
            if live_df.empty:
                # Retry once after cache clear to recover from transient API/network issues.
                fetch_live_market_data.clear()
                live_df = fetch_live_market_data(period="1y", interval="1d")

            if not live_df.empty:
                df = merge_live_market_data(df, live_df)
                live_data_enabled = True
                live_data_provider = "Yahoo Finance API"
                live_points = len(live_df)
                live_latest = pd.to_datetime(live_df["Date"]).max()
                live_data_status = f"Live API active (latest: {live_latest:%Y-%m-%d})"
            else:
                live_data_status = "Live API returned no rows after retry; using historical CSV"
        except Exception as exc:
            live_data_status = f"Live API unavailable; using historical CSV ({str(exc)[:70]})"

    event_df = make_event_table(df)
    st.caption(f"Data mode: {live_data_status} | provider: {live_data_provider} | live rows fetched: {live_points}")

    dff = df[(df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)].copy()

    if dff.empty:
        st.warning("No rows available for the selected date range.")
        return

    latest = dff.iloc[-1]
    prev = dff.iloc[-2] if len(dff) > 1 else dff.iloc[-1]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Brent Oil", f"{latest['Brent_Oil_Close']:.2f}", f"{latest['Brent_Oil_Close'] - prev['Brent_Oil_Close']:.2f}")
    k2.metric("S&P 500", f"{latest['SP500_Stock_Close']:.2f}", f"{latest['SP500_Stock_Close'] - prev['SP500_Stock_Close']:.2f}")
    k3.metric(
        "Conflict Intensity",
        f"{latest['Conflict_Intensity_Index']:.2f}",
        f"{latest['Conflict_Intensity_Index'] - prev['Conflict_Intensity_Index']:.2f}",
    )
    k4.metric(
        "CO2 Estimate",
        f"{latest['Estimated_CO2_Tonnes']:.0f}",
        f"{latest['Estimated_CO2_Tonnes'] - prev['Estimated_CO2_Tonnes']:.0f}",
    )

    st.subheader("Dataset Snapshot")
    st.dataframe(dff.tail(8), width="stretch")

    st.subheader("Analytics Report")
    analysis_cols = [
        "Brent_Oil_Close",
        "SP500_Stock_Close",
        "Gold_Close",
        "Conflict_Intensity_Index",
        "Inflation_Pressure_Idx",
        "Estimated_CO2_Tonnes",
    ]
    report_df = dff[["Date", *analysis_cols]].dropna().copy()

    if report_df.empty:
        st.info("Not enough overlapping data to generate analytics report.")
    else:
        summary = report_df[analysis_cols].agg(["mean", "min", "max"]).T
        summary.columns = ["Mean", "Min", "Max"]
        summary = summary.round(3)

        cor_oil_stock = report_df["Brent_Oil_Close"].corr(report_df["SP500_Stock_Close"])
        cor_conf_oil = report_df["Conflict_Intensity_Index"].corr(report_df["Brent_Oil_Close"])
        cor_conf_inf = report_df["Conflict_Intensity_Index"].corr(report_df["Inflation_Pressure_Idx"])

        start_row = report_df.iloc[0]
        end_row = report_df.iloc[-1]
        oil_change_pct = (end_row["Brent_Oil_Close"] / start_row["Brent_Oil_Close"] - 1) * 100
        stock_change_pct = (end_row["SP500_Stock_Close"] / start_row["SP500_Stock_Close"] - 1) * 100
        conf_change_pct = (end_row["Conflict_Intensity_Index"] / start_row["Conflict_Intensity_Index"] - 1) * 100

        r1, r2 = st.columns([1.2, 1])
        with r1:
            st.markdown("#### Key Findings")
            st.markdown(f"- Oil vs Stock correlation: **{cor_oil_stock:.3f}**")
            st.markdown(f"- Conflict vs Oil correlation: **{cor_conf_oil:.3f}**")
            st.markdown(f"- Conflict vs Inflation correlation: **{cor_conf_inf:.3f}**")
            st.markdown(f"- Brent Oil change over selected range: **{oil_change_pct:+.2f}%**")
            st.markdown(f"- S&P 500 change over selected range: **{stock_change_pct:+.2f}%**")
            st.markdown(f"- Conflict intensity change over selected range: **{conf_change_pct:+.2f}%**")

        with r2:
            st.markdown("#### Summary Statistics")
            st.dataframe(summary, width="stretch")

    tab_a, tab_b, tab_c, tab_d, tab_e, tab_f, tab_g, tab_h, tab_i = st.tabs(
        [
            "A. Time-Series Correlation",
            "B. Multi-Axis",
            "C. Geospatial",
            "D. Correlation Heatmap",
            "E. Event Impact",
            "F. Causal / Lag",
            "G. Interactive Explorer",
            "H. Distribution & Regime",
            "I. Pattern & Risk",
        ]
    )

    with tab_a:
        st.markdown("### Dynamic Trend Explorer")
        if not selected_metrics:
            st.info("Select at least one metric from the sidebar to render the trend explorer.")
        else:
            trend_fig = go.Figure()
            for metric in selected_metrics:
                series = dff[metric].copy()
                if normalize_series:
                    denom = series.max() - series.min()
                    if pd.notna(denom) and denom != 0:
                        series = (series - series.min()) / denom
                if rolling_window > 1:
                    series = series.rolling(rolling_window, min_periods=1).mean()

                trend_fig.add_trace(
                    go.Scatter(
                        x=dff["Date"],
                        y=series,
                        mode="lines",
                        name=metric,
                        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}<extra>" + metric + "</extra>",
                    )
                )

            trend_fig.update_layout(
                height=420,
                hovermode="x unified",
                yaxis_title="Normalized" if normalize_series else "Value",
            )
            if show_event_overlays:
                y_ref = 1 if normalize_series else np.nanmax(dff[selected_metrics].to_numpy())
                trend_fig = add_event_annotations(trend_fig, event_df, y_ref if pd.notna(y_ref) else 1)
            st.plotly_chart(trend_fig, width="stretch")

        st.markdown("### Oil prices vs Stock market")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=dff["Date"], y=dff["Brent_Oil_Close"], mode="lines+markers", name="Brent Oil"))
        fig1.add_trace(go.Scatter(x=dff["Date"], y=dff["SP500_Stock_Close"], mode="lines+markers", name="Stock Index"))
        fig1.update_layout(height=420, hovermode="x unified")
        st.plotly_chart(fig1, width="stretch")
        corr_os = dff["Brent_Oil_Close"].corr(dff["SP500_Stock_Close"])
        st.metric("Oil-Stock Correlation", f"{corr_os:.3f}" if pd.notna(corr_os) else "N/A")

        st.markdown("### Conflict intensity vs Oil price")
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=dff["Date"],
                y=dff["Conflict_Intensity_Index"],
                mode="lines+markers",
                name="Conflict Intensity",
            )
        )
        fig2.add_trace(go.Scatter(x=dff["Date"], y=dff["Brent_Oil_Close"], mode="lines+markers", name="Brent Oil"))
        fig2.update_layout(height=420, hovermode="x unified")
        st.plotly_chart(fig2, width="stretch")
        corr_co = dff["Conflict_Intensity_Index"].corr(dff["Brent_Oil_Close"])
        st.metric("Conflict-Oil Correlation", f"{corr_co:.3f}" if pd.notna(corr_co) else "N/A")

        st.markdown("### CO2 emissions vs War timeline")
        fig3 = go.Figure()
        fig3.add_trace(
            go.Scatter(
                x=dff["Date"],
                y=dff["Estimated_CO2_Tonnes"],
                mode="lines+markers",
                name="Estimated CO2",
            )
        )
        fig3.add_trace(
            go.Scatter(
                x=dff["Date"],
                y=dff["Daily_Attacks"],
                mode="lines",
                name="War Timeline (Daily Attacks)",
                yaxis="y2",
                opacity=0.55,
            )
        )
        fig3.update_layout(
            height=430,
            hovermode="x unified",
            yaxis=dict(title="Estimated CO2 Tonnes"),
            yaxis2=dict(title="Daily Attacks", overlaying="y", side="right"),
        )
        st.plotly_chart(fig3, width="stretch")

    with tab_b:
        st.markdown("### Multi-Axis Visualization")
        fig_multi = go.Figure()
        fig_multi.add_trace(go.Scatter(x=dff["Date"], y=dff["Brent_Oil_Close"], name="Oil Price", yaxis="y1"))
        fig_multi.add_trace(go.Scatter(x=dff["Date"], y=dff["SP500_Stock_Close"], name="Stock Index", yaxis="y2"))
        fig_multi.add_trace(go.Scatter(x=dff["Date"], y=dff["Estimated_CO2_Tonnes"], name="CO2 Emissions", yaxis="y3"))

        fig_multi.update_layout(
            height=520,
            hovermode="x unified",
            xaxis=dict(title="Time"),
            yaxis=dict(title="Oil Prices", side="left"),
            yaxis2=dict(title="Stock Index", overlaying="y", side="right"),
            yaxis3=dict(
                title="CO2 Emissions",
                anchor="free",
                overlaying="y",
                side="right",
                position=0.95,
            ),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_multi, width="stretch")

    with tab_c:
        st.markdown("### Interactive Globe Visualization")
        conflict_points, route_points, pollution_points = build_geo_layers(dff)

        g1, g2, g3 = st.columns(3)
        with g1:
            projection_mode = st.selectbox(
                "Projection",
                ["orthographic", "natural earth", "equirectangular"],
                index=0,
            )
        with g2:
            globe_zoom = st.slider("Globe zoom", 0.8, 2.2, 1.35, 0.05)
        with g3:
            rotation_lon = st.slider("Rotate longitude", -180, 180, 56)

        g4, g5 = st.columns(2)
        with g4:
            rotation_lat = st.slider("Rotate latitude", -70, 70, 25)
        with g5:
            show_country_borders = st.toggle("Show country borders", value=True)

        show_conflict = st.checkbox("Show conflict zones", value=True)
        show_routes = st.checkbox("Show oil routes", value=True)
        show_pollution = st.checkbox("Show pollution hotspots", value=True)

        fig_geo = go.Figure()
        if show_conflict:
            fig_geo.add_trace(
                go.Scattergeo(
                    lat=conflict_points["lat"],
                    lon=conflict_points["lon"],
                    text=conflict_points["Zone"],
                    mode="markers",
                    marker=dict(size=np.clip(conflict_points["Intensity"] / 2, 8, 26), color="crimson", opacity=0.8),
                    customdata=conflict_points[["Intensity"]],
                    hovertemplate="%{text}<br>Intensity: %{customdata[0]:.2f}<extra>Conflict Zone</extra>",
                    name="Conflict Zones",
                )
            )

        if show_routes:
            fig_geo.add_trace(
                go.Scattergeo(
                    lat=route_points["lat"],
                    lon=route_points["lon"],
                    text=route_points["Route"],
                    mode="lines+markers",
                    marker=dict(size=7, color="royalblue"),
                    line=dict(width=3, color="royalblue"),
                    hovertemplate="%{text}<extra>Oil Route Node</extra>",
                    name="Oil Routes (Strait of Hormuz)",
                )
            )

        if show_pollution:
            fig_geo.add_trace(
                go.Scattergeo(
                    lat=pollution_points["lat"],
                    lon=pollution_points["lon"],
                    text=pollution_points["Hotspot"],
                    mode="markers",
                    marker=dict(
                        size=np.clip(pollution_points["CO2_Proxy"] / 30000, 10, 28),
                        color="darkgreen",
                        opacity=0.75,
                    ),
                    customdata=pollution_points[["CO2_Proxy"]],
                    hovertemplate="%{text}<br>CO2 proxy: %{customdata[0]:,.0f}<extra>Pollution Hotspot</extra>",
                    name="Pollution Hotspots",
                )
            )

        fig_geo.update_layout(
            height=620,
            geo=dict(
                projection_type=projection_mode,
                projection_rotation=dict(lon=rotation_lon, lat=rotation_lat),
                projection_scale=globe_zoom,
                showland=True,
                landcolor="rgb(238, 236, 223)",
                oceancolor="rgb(199, 224, 255)",
                showocean=True,
                showcountries=show_country_borders,
                countrycolor="rgba(90,90,90,0.45)",
                coastlinecolor="rgba(70,70,70,0.5)",
            ),
            legend=dict(orientation="h", y=1.02),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_geo, width="stretch")
        st.caption(
            "Use projection, rotation, zoom, and layer controls to explore this as an interactive globe."
        )

    with tab_d:
        st.markdown("### Heatmap Correlation Matrix")
        default_heatmap_cols = [
            "Brent_Oil_Close",
            "SP500_Stock_Close",
            "Gold_Close",
            "Inflation_Pressure_Idx",
            "Estimated_CO2_Tonnes",
        ]
        heatmap_cols = st.multiselect(
            "Select variables for correlation heatmap",
            options=metric_options,
            default=default_heatmap_cols,
        )

        if len(heatmap_cols) < 2:
            st.info("Pick at least two variables to build a heatmap.")
        else:
            corr_df = dff[heatmap_cols].corr()
            fig_heat = px.imshow(
                corr_df,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
            )
            fig_heat.update_layout(height=480)
            st.plotly_chart(fig_heat, width="stretch")

    with tab_e:
        st.markdown("### Event Impact Visualization")

        if event_df.empty:
            filtered_events = event_df
            st.info("No proxy events detected in current dataset.")
        else:
            selected_event_types = st.multiselect(
                "Event types",
                options=sorted(event_df["Event"].unique().tolist()),
                default=sorted(event_df["Event"].unique().tolist()),
            )
            filtered_events = event_df[event_df["Event"].isin(selected_event_types)]

        fig_event = go.Figure()
        fig_event.add_trace(go.Scatter(x=dff["Date"], y=dff["Brent_Oil_Close"], mode="lines+markers", name="Brent Oil"))
        fig_event.add_trace(
            go.Scatter(
                x=dff["Date"],
                y=dff["SP500_Stock_Close"],
                mode="lines+markers",
                name="Stock Index",
                yaxis="y2",
            )
        )
        fig_event.update_layout(
            height=500,
            hovermode="x unified",
            yaxis=dict(title="Brent Oil"),
            yaxis2=dict(title="Stock Index", overlaying="y", side="right"),
        )

        y_ref = np.nanmax(dff["Brent_Oil_Close"].values) if dff["Brent_Oil_Close"].notna().any() else 1
        fig_event = add_event_annotations(fig_event, filtered_events, y_ref)
        st.plotly_chart(fig_event, width="stretch")

        st.dataframe(filtered_events, width="stretch")

        if not filtered_events.empty:
            impact_window = st.slider("Impact window around event (days)", 1, 14, 5)
            impact_rows = []
            for _, row in filtered_events.iterrows():
                event_date = row["Date"]
                before_mean = dff[
                    (dff["Date"] < event_date) & (dff["Date"] >= event_date - pd.Timedelta(days=impact_window))
                ]["Brent_Oil_Close"].mean()
                after_mean = dff[
                    (dff["Date"] > event_date) & (dff["Date"] <= event_date + pd.Timedelta(days=impact_window))
                ]["Brent_Oil_Close"].mean()
                impact_rows.append(
                    {
                        "Date": event_date,
                        "Event": row["Event"],
                        "Before": before_mean,
                        "After": after_mean,
                        "Change": after_mean - before_mean,
                    }
                )

            impact_df = pd.DataFrame(impact_rows)
            if not impact_df.empty:
                impact_fig = px.bar(
                    impact_df,
                    x="Date",
                    y="Change",
                    color="Event",
                    hover_data=["Before", "After"],
                    title="Brent Oil mean change after selected events",
                )
                st.plotly_chart(impact_fig, width="stretch")

    with tab_f:
        st.markdown("### Causal / Lag Analysis")

        lag_window = st.slider("Lag window for detailed plots", lag_min, lag_max, (lag_min, lag_max))
        lag_start, lag_end = lag_window

        st.markdown("#### Oil -> Stock (3-5 days lag)")
        lag_corr_os = compute_lag_corr(dff, "Brent_Oil_Close", "SP500_Stock_Close", max_lag=15)
        lag_corr_os_window = lag_corr_os[(lag_corr_os["Lag_Days"] >= lag_start) & (lag_corr_os["Lag_Days"] <= lag_end)]

        fig_lag_os = go.Figure(
            go.Bar(x=lag_corr_os_window["Lag_Days"], y=lag_corr_os_window["Correlation"], name="Lag Corr")
        )
        fig_lag_os.update_layout(height=400, xaxis_title="Lag (days)", yaxis_title="Correlation")
        st.plotly_chart(fig_lag_os, width="stretch")

        # Visual lag plot for 3-5 day range
        cols = st.columns(3)
        for idx, lag in enumerate(range(3, 6)):
            with cols[idx]:
                temp = dff[["Brent_Oil_Close", "SP500_Stock_Close"]].copy()
                temp["Oil_lagged"] = temp["Brent_Oil_Close"].shift(lag)
                scat = px.scatter(
                    temp,
                    x="Oil_lagged",
                    y="SP500_Stock_Close",
                    title=f"Lag {lag} days",
                    trendline="ols",
                )
                st.plotly_chart(scat, width="stretch")

        st.markdown("#### Conflict -> Inflation (long-term)")
        lag_corr_ci = compute_lag_corr(dff, "Conflict_Intensity_Index", "Inflation_Pressure_Idx", max_lag=20)

        fig_lag_ci = go.Figure(
            go.Scatter(x=lag_corr_ci["Lag_Days"], y=lag_corr_ci["Correlation"], mode="lines+markers", name="Lag Corr")
        )
        fig_lag_ci.update_layout(height=400, xaxis_title="Lag (days)", yaxis_title="Correlation")
        st.plotly_chart(fig_lag_ci, width="stretch")

        best_oil_stock = lag_corr_os.loc[lag_corr_os["Correlation"].abs().idxmax()]
        best_conf_inf = lag_corr_ci.loc[lag_corr_ci["Correlation"].abs().idxmax()]

        c1, c2 = st.columns(2)
        c1.metric(
            "Best |Oil -> Stock| lag",
            f"{int(best_oil_stock['Lag_Days'])} days",
            f"corr={best_oil_stock['Correlation']:.3f}",
        )
        c2.metric(
            "Best |Conflict -> Inflation| lag",
            f"{int(best_conf_inf['Lag_Days'])} days",
            f"corr={best_conf_inf['Correlation']:.3f}",
        )

    with tab_g:
        st.markdown("### Custom Variable Explorer")
        c1, c2, c3 = st.columns(3)
        with c1:
            x_metric = st.selectbox("X-axis", metric_options, index=0)
        with c2:
            y_metric = st.selectbox("Y-axis", metric_options, index=1)
        with c3:
            size_metric = st.selectbox("Bubble Size", metric_options, index=3)

        show_trendline = st.checkbox("Show trendline", value=True)

        scatter_cols = ["Date", x_metric, y_metric, size_metric, "Conflict_Intensity_Index"]
        scatter_cols = list(dict.fromkeys(scatter_cols))
        scatter_df = dff[scatter_cols].dropna().copy()

        if scatter_df.empty:
            st.info("No valid rows available for selected variables.")
        else:
            ci_rank = scatter_df["Conflict_Intensity_Index"].rank(method="first", pct=True)
            scatter_df["Conflict_Regime"] = pd.cut(
                ci_rank,
                bins=[0, 1 / 3, 2 / 3, 1],
                labels=["Low", "Medium", "High"],
                include_lowest=True,
            )

            scatter_fig = px.scatter(
                scatter_df,
                x=x_metric,
                y=y_metric,
                size=size_metric,
                color="Conflict_Regime",
                hover_data=["Date"],
                trendline="ols" if show_trendline else None,
                title=f"{y_metric} vs {x_metric} (bubble size: {size_metric})",
            )
            scatter_fig.update_layout(height=520)
            st.plotly_chart(scatter_fig, width="stretch")

            corr_val = scatter_df[x_metric].corr(scatter_df[y_metric])
            st.metric("Pearson correlation", f"{corr_val:.3f}" if pd.notna(corr_val) else "N/A")

    with tab_h:
        st.markdown("### Distribution Analysis")
        dist_col1, dist_col2 = st.columns(2)
        with dist_col1:
            dist_metric = st.selectbox(
                "Metric for distribution",
                metric_options,
                index=0,
                key="dist_metric",
            )
        with dist_col2:
            dist_bins = st.slider("Histogram bins", 10, 80, 30, key="dist_bins")

        hist_fig = px.histogram(
            dff,
            x=dist_metric,
            nbins=dist_bins,
            marginal="box",
            title=f"Distribution of {dist_metric}",
        )
        hist_fig.update_layout(height=420)
        st.plotly_chart(hist_fig, width="stretch")

        st.markdown("### Regime Comparison")
        regime_df = dff[[dist_metric, "Conflict_Intensity_Index"]].dropna().copy()
        if regime_df.empty:
            st.info("Not enough data for regime comparison.")
        else:
            ci_rank = regime_df["Conflict_Intensity_Index"].rank(method="first", pct=True)
            regime_df["Conflict_Regime"] = pd.cut(
                ci_rank,
                bins=[0, 1 / 3, 2 / 3, 1],
                labels=["Low", "Medium", "High"],
                include_lowest=True,
            )
            box_fig = px.box(
                regime_df,
                x="Conflict_Regime",
                y=dist_metric,
                color="Conflict_Regime",
                points="all",
                title=f"{dist_metric} across conflict regimes",
            )
            box_fig.update_layout(height=420)
            st.plotly_chart(box_fig, width="stretch")

        st.markdown("### Scatter Matrix")
        matrix_metrics = st.multiselect(
            "Choose 2-4 metrics",
            options=metric_options,
            default=["Brent_Oil_Close", "SP500_Stock_Close", "Conflict_Intensity_Index", "Inflation_Pressure_Idx"],
            key="matrix_metrics",
        )
        if len(matrix_metrics) < 2:
            st.info("Pick at least two metrics for scatter-matrix view.")
        else:
            matrix_df = dff[matrix_metrics].dropna()
            if matrix_df.empty:
                st.info("No overlapping rows for selected matrix metrics.")
            else:
                matrix_fig = px.scatter_matrix(
                    matrix_df,
                    dimensions=matrix_metrics[:4],
                    title="Pairwise relationships",
                )
                matrix_fig.update_traces(diagonal_visible=False, showupperhalf=False)
                matrix_fig.update_layout(height=640)
                st.plotly_chart(matrix_fig, width="stretch")

    with tab_i:
        st.markdown("### Calendar Pattern Heatmap")
        pattern_metric = st.selectbox(
            "Metric for pattern heatmap",
            metric_options,
            index=0,
            key="pattern_metric",
        )
        pattern_df = dff[["Date", pattern_metric]].dropna().copy()
        if pattern_df.empty:
            st.info("Not enough data to build calendar pattern heatmap.")
        else:
            pattern_df["Month"] = pattern_df["Date"].dt.strftime("%b")
            pattern_df["Weekday"] = pattern_df["Date"].dt.day_name().str.slice(0, 3)
            weekday_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

            cal_pivot = pattern_df.pivot_table(index="Weekday", columns="Month", values=pattern_metric, aggfunc="mean")
            cal_pivot = cal_pivot.reindex(index=weekday_order)
            cal_pivot = cal_pivot[[m for m in month_order if m in cal_pivot.columns]]

            cal_fig = px.imshow(
                cal_pivot,
                aspect="auto",
                color_continuous_scale="YlOrRd",
                title=f"Average {pattern_metric} by weekday and month",
            )
            cal_fig.update_layout(height=420)
            st.plotly_chart(cal_fig, width="stretch")

        st.markdown("### Rolling Volatility and Drawdown")
        risk_col1, risk_col2 = st.columns(2)
        with risk_col1:
            risk_metric = st.selectbox(
                "Metric for risk view",
                metric_options,
                index=0,
                key="risk_metric",
            )
        with risk_col2:
            risk_window = st.slider("Risk rolling window (days)", 3, 30, 10, key="risk_window")

        risk_df = dff[["Date", risk_metric]].dropna().copy()
        if len(risk_df) < 3:
            st.info("Need at least 3 points for volatility and drawdown charts.")
        else:
            risk_df["Pct_Change"] = risk_df[risk_metric].pct_change()
            min_periods = max(2, risk_window // 2)
            risk_df["Rolling_Volatility"] = risk_df["Pct_Change"].rolling(risk_window, min_periods=min_periods).std() * 100

            vol_fig = go.Figure()
            vol_fig.add_trace(
                go.Scatter(
                    x=risk_df["Date"],
                    y=risk_df["Rolling_Volatility"],
                    mode="lines",
                    name="Rolling Volatility (%)",
                )
            )
            vol_fig.update_layout(
                height=360,
                title=f"Rolling volatility of {risk_metric}",
                yaxis_title="Percent",
                hovermode="x unified",
            )
            st.plotly_chart(vol_fig, width="stretch")

            risk_df["Growth_Index"] = (1 + risk_df["Pct_Change"].fillna(0)).cumprod()
            running_peak = risk_df["Growth_Index"].cummax()
            risk_df["Drawdown"] = (risk_df["Growth_Index"] / running_peak - 1) * 100

            dd_fig = px.area(
                risk_df,
                x="Date",
                y="Drawdown",
                title=f"Drawdown profile of {risk_metric}",
            )
            dd_fig.update_layout(height=360, yaxis_title="Drawdown (%)")
            st.plotly_chart(dd_fig, width="stretch")


if __name__ == "__main__":
    main()