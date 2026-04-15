import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Iran Conflict Financial Dashboard", layout="wide")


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
    st.title("Iran Conflict Financial Dashboard (Interactive)")
    st.caption("Time-series, correlation, geospatial, event impact, and lag analysis")

    df = load_data("iran_conflict_financial_complete_2026.csv")
    event_df = make_event_table(df)

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    with st.sidebar:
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

    dff = df[(df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)].copy()

    st.subheader("Dataset Snapshot")
    st.dataframe(dff.tail(8), use_container_width=True)

    tab_a, tab_b, tab_c, tab_d, tab_e, tab_f = st.tabs(
        [
            "A. Time-Series Correlation",
            "B. Multi-Axis",
            "C. Geospatial",
            "D. Correlation Heatmap",
            "E. Event Impact",
            "F. Causal / Lag",
        ]
    )

    with tab_a:
        st.markdown("### Oil prices vs Stock market")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=dff["Date"], y=dff["Brent_Oil_Close"], mode="lines+markers", name="Brent Oil"))
        fig1.add_trace(go.Scatter(x=dff["Date"], y=dff["SP500_Stock_Close"], mode="lines+markers", name="Stock Index"))
        fig1.update_layout(height=420, hovermode="x unified")
        st.plotly_chart(fig1, use_container_width=True)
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
        st.plotly_chart(fig2, use_container_width=True)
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
        st.plotly_chart(fig3, use_container_width=True)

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
        st.plotly_chart(fig_multi, use_container_width=True)

    with tab_c:
        st.markdown("### Geospatial Visualization")
        conflict_points, route_points, pollution_points = build_geo_layers(dff)

        fig_geo = go.Figure()
        fig_geo.add_trace(
            go.Scattergeo(
                lat=conflict_points["lat"],
                lon=conflict_points["lon"],
                text=conflict_points["Zone"],
                mode="markers",
                marker=dict(size=np.clip(conflict_points["Intensity"] / 2, 8, 26), color="crimson", opacity=0.75),
                name="Conflict Zones",
            )
        )

        fig_geo.add_trace(
            go.Scattergeo(
                lat=route_points["lat"],
                lon=route_points["lon"],
                text=route_points["Route"],
                mode="lines+markers",
                marker=dict(size=6, color="royalblue"),
                line=dict(width=3, color="royalblue"),
                name="Oil Routes (Strait of Hormuz)",
            )
        )

        fig_geo.add_trace(
            go.Scattergeo(
                lat=pollution_points["lat"],
                lon=pollution_points["lon"],
                text=pollution_points["Hotspot"],
                mode="markers",
                marker=dict(size=np.clip(pollution_points["CO2_Proxy"] / 30000, 10, 28), color="darkgreen", opacity=0.7),
                name="Pollution Hotspots",
            )
        )

        fig_geo.update_layout(
            height=560,
            geo=dict(
                scope="asia",
                projection_type="natural earth",
                showland=True,
                landcolor="rgb(238, 236, 223)",
                oceancolor="rgb(199, 224, 255)",
                showocean=True,
                lataxis=dict(range=[18, 40]),
                lonaxis=dict(range=[44, 66]),
            ),
            legend=dict(orientation="h", y=1.02),
        )
        st.plotly_chart(fig_geo, use_container_width=True)
        st.caption(
            "Map layers use region coordinates and intensity proxies derived from available dataset fields."
        )

    with tab_d:
        st.markdown("### Heatmap Correlation Matrix")
        heatmap_cols = [
            "Brent_Oil_Close",
            "SP500_Stock_Close",
            "Gold_Close",
            "Inflation_Pressure_Idx",
            "Estimated_CO2_Tonnes",
        ]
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
        st.plotly_chart(fig_heat, use_container_width=True)

    with tab_e:
        st.markdown("### Event Impact Visualization")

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
        fig_event = add_event_annotations(fig_event, event_df, y_ref)
        st.plotly_chart(fig_event, use_container_width=True)

        st.dataframe(event_df, use_container_width=True)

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
        st.plotly_chart(fig_lag_os, use_container_width=True)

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
                st.plotly_chart(scat, use_container_width=True)

        st.markdown("#### Conflict -> Inflation (long-term)")
        lag_corr_ci = compute_lag_corr(dff, "Conflict_Intensity_Index", "Inflation_Pressure_Idx", max_lag=20)

        fig_lag_ci = go.Figure(
            go.Scatter(x=lag_corr_ci["Lag_Days"], y=lag_corr_ci["Correlation"], mode="lines+markers", name="Lag Corr")
        )
        fig_lag_ci.update_layout(height=400, xaxis_title="Lag (days)", yaxis_title="Correlation")
        st.plotly_chart(fig_lag_ci, use_container_width=True)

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


if __name__ == "__main__":
    main()
