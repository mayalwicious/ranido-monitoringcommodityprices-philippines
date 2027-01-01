import streamlit as st
import pandas as pd
import plotly.express as px

from csv_matcher import (
    build_sample_long_csv,
    compare_datasets,
    has_original_backup,
    merge_datasets,
    parse_uploaded_csv,
    recalculate_indicators_and_priorities,
    restore_original_backup,
    save_merged_dataset_permanently,
)

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Food Commodity Price Monitoring DSS",
    page_icon="📊",
    layout="wide"
)


# -----------------------------------------
# LOAD DATA
# -----------------------------------------

@st.cache_data
def load_data():
    prices = pd.read_csv("food_commodity_prices_clean.csv")
    indicators = pd.read_csv("commodity_indicators.csv")
    priorities = pd.read_csv("commodity_priority_results.csv")

    prices["Period"] = pd.to_datetime(prices["Period"])
    prices["Geolocation"] = (
        prices["Geolocation"].astype(str).str.strip().str.title()
    )

    prices["Retail Price"] = pd.to_numeric(
        prices["Retail Price"], errors="coerce"
    )

    return prices, indicators, priorities


try:
    base_prices, base_indicators, base_priorities = load_data()
except FileNotFoundError as error:
    st.error(f"Required data file not found: {error}")
    st.stop()


# Determine active dataset (saved on disk vs. temporary session preview)
preview_active = bool(st.session_state.get("preview_active", False))

if preview_active:
    prices = st.session_state["preview_prices"].copy()
    indicators = st.session_state["preview_indicators"].copy()
    priorities = st.session_state["preview_priorities"].copy()
else:
    prices = base_prices.copy()
    indicators = base_indicators.copy()
    priorities = base_priorities.copy()


def _reset_session_preview():
    for key in (
        "preview_active",
        "preview_prices",
        "preview_indicators",
        "preview_priorities",
        "preview_period_note",
        "preview_summary_text",
    ):
        st.session_state.pop(key, None)


# -----------------------------------------
# HEADER
# -----------------------------------------

st.title("Philippine Food Commodity Price Monitoring DSS")

st.markdown(
    """
    **Decision Support System for Food Price Monitoring**

    Analyze historical retail prices, identify notable price
    movements, compare imported CSV datasets, and determine which
    commodities may require closer monitoring.
    """
)

coverage_start = prices["Period"].min().strftime("%B %Y")
coverage_end = prices["Period"].max().strftime("%B %Y")

st.caption(
    "Data source: Philippine Statistics Authority (PSA) | "
    f"Coverage: {coverage_start} – {coverage_end}, subject to availability"
)

if "flash_message" in st.session_state:
    st.success(st.session_state.pop("flash_message"))

if preview_active:
    banner_col1, banner_col2 = st.columns([4, 1])
    with banner_col1:
        preview_detail = st.session_state.get("preview_summary_text", "")
        st.warning(
            "**Session Preview Mode Active:** The dashboard is displaying merged CSV data "
            "in memory only. Project CSV files on disk have not been modified."
            + (f" ({preview_detail})" if preview_detail else "")
        )
    with banner_col2:
        if st.button("Reset to Saved Data", key="banner_reset_preview", use_container_width=True):
            _reset_session_preview()
            st.session_state["flash_message"] = "Reset to the saved project dataset."
            st.rerun()


# -----------------------------------------
# SIDEBAR FILTERS & DATASET STATUS
# -----------------------------------------

st.sidebar.title("📊 Food Price DSS")

st.sidebar.caption(
    "Philippine Food Commodity Price Monitoring"
)

st.sidebar.divider()

st.sidebar.header("Dashboard Filters")

commodities = sorted(prices["Commodity"].unique())

selected_commodity = st.sidebar.selectbox(
    "Select Commodity",
    commodities
)

min_date = prices["Period"].min().date()
max_date = prices["Period"].max().date()

selected_dates = st.sidebar.date_input(
    "Select Analysis Period",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

st.sidebar.divider()
st.sidebar.subheader("Dataset Status")

if preview_active:
    st.sidebar.warning("Mode: Session Preview (Unsaved)")
else:
    st.sidebar.info("Mode: Saved Project CSVs")

st.sidebar.caption(
    f"{prices['Commodity'].nunique()} commodities | {len(prices):,} price records"
)

if preview_active:
    if st.sidebar.button("Reset Session Preview", key="sidebar_reset_preview", use_container_width=True):
        _reset_session_preview()
        st.session_state["flash_message"] = "Reset to the saved project dataset."
        st.rerun()


# -----------------------------------------
# MAIN TABS
# -----------------------------------------

tab_dashboard, tab_import = st.tabs(
    ["📊 Monitoring Dashboard", "📥 CSV Import & Matching"]
)


# =========================================
# TAB 1: MONITORING DASHBOARD
# =========================================

with tab_dashboard:
    valid_date_selection = True

    if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
        st.warning("Please select both a start date and an end date.")
        valid_date_selection = False
    else:
        start_date, end_date = selected_dates
        if start_date > end_date:
            st.error("The start date cannot be later than the end date.")
            valid_date_selection = False

    if valid_date_selection:
        # -----------------------------------------
        # FILTER DATA
        # -----------------------------------------

        filtered = prices[
            (prices["Commodity"] == selected_commodity)
            & (prices["Period"] >= pd.Timestamp(start_date))
            & (prices["Period"] <= pd.Timestamp(end_date))
        ].sort_values("Period")

        if filtered.empty:
            st.warning("No price records are available for this selection.")
        else:
            first_price = filtered.iloc[0]["Retail Price"]
            latest_price = filtered.iloc[-1]["Retail Price"]

            if first_price != 0:
                period_change = ((latest_price - first_price) / first_price) * 100
            else:
                period_change = None

            average_price = filtered["Retail Price"].mean()

            if len(filtered) > 1 and average_price != 0:
                variability = (
                    filtered["Retail Price"].std() / average_price
                ) * 100
            else:
                variability = None

            # -----------------------------------------
            # SELECTED COMMODITY INDICATORS
            # -----------------------------------------

            selected_indicator = indicators[
                indicators["Commodity"] == selected_commodity
            ] if not indicators.empty else pd.DataFrame()

            selected_priority = priorities[
                priorities["Commodity"] == selected_commodity
            ] if not priorities.empty else pd.DataFrame()

            # -----------------------------------------
            # DASHBOARD SUMMARY
            # -----------------------------------------

            st.subheader("Commodity Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Available Records",
                len(filtered)
            )

            col2.metric(
                "Latest Retail Price",
                f"{latest_price:,.2f}"
            )

            col3.metric(
                "Price Change in Selected Period",
                f"{period_change:+.2f}%"
                if period_change is not None else "N/A"
            )

            col4.metric(
                "Price Variability (CV)",
                f"{variability:.2f}%"
                if variability is not None else "N/A"
            )

            st.caption(
                "Price values are displayed as recorded in the PSA dataset. "
                "Refer to the original PSA source metadata for the applicable unit."
            )

            # -----------------------------------------
            # PRICE TREND CHART
            # -----------------------------------------

            st.subheader(f"Historical Price Trend: {selected_commodity}")

            fig = px.line(
                filtered,
                x="Period",
                y="Retail Price",
                markers=True,
                title="Monthly Retail Price Movement"
            )

            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Retail Price",
                hovermode="x unified"
            )

            st.plotly_chart(fig, use_container_width=True)

            # -----------------------------------------
            # THREE-MONTH MOVING AVERAGE FORECAST
            # -----------------------------------------

            st.divider()
            st.subheader("Predictive Analysis: 3-Month Moving Average")

            st.write(
                "The system estimates the next month's retail price using "
                "the average of the latest three consecutive monthly prices. "
                "Historical backtesting is also provided to evaluate the method."
            )

            # Get the complete historical records for the selected commodity
            commodity_history = prices[
                prices["Commodity"] == selected_commodity
            ].copy()

            commodity_history["Month"] = (
                commodity_history["Period"].dt.to_period("M")
            )

            # Create a continuous monthly time series
            monthly_prices = commodity_history.groupby("Month")[
                "Retail Price"
            ].mean()

            all_months = pd.period_range(
                start=monthly_prices.index.min(),
                end=monthly_prices.index.max(),
                freq="M"
            )

            monthly_prices = monthly_prices.reindex(all_months)

            # Backtest: predict each month using the previous three months
            backtest_forecast = (
                monthly_prices.rolling(window=3, min_periods=3)
                .mean()
                .shift(1)
            )

            evaluation = pd.DataFrame({
                "Actual Price": monthly_prices,
                "Forecast Price": backtest_forecast
            }).dropna()

            # Forecast the next month using the latest three consecutive months
            last_three_months = monthly_prices.tail(3)

            if len(last_three_months) == 3 and last_three_months.notna().all():

                next_month_forecast = last_three_months.mean()
                forecast_month = monthly_prices.index[-1] + 1

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Estimated Price for " + forecast_month.strftime("%B %Y"),
                    f"{next_month_forecast:,.2f}"
                )

                if not evaluation.empty:
                    mae = (
                        evaluation["Actual Price"] -
                        evaluation["Forecast Price"]
                    ).abs().mean()

                    mape = (
                        (
                            evaluation["Actual Price"] -
                            evaluation["Forecast Price"]
                        ).abs() / evaluation["Actual Price"].abs()
                    ).mean() * 100

                    col2.metric("Backtesting MAE", f"{mae:,.2f}")
                    col3.metric("Backtesting MAPE", f"{mape:.2f}%")

                # Prepare actual and forecast values for visualization
                forecast_chart = pd.DataFrame({
                    "Month": monthly_prices.index.to_timestamp(),
                    "Actual Retail Price": monthly_prices.values,
                    "3-Month MA Forecast": backtest_forecast.values
                })

                # Append the next-month forecast
                next_row = pd.DataFrame({
                    "Month": [forecast_month.to_timestamp()],
                    "Actual Retail Price": [None],
                    "3-Month MA Forecast": [next_month_forecast]
                })

                forecast_chart = pd.concat(
                    [forecast_chart, next_row],
                    ignore_index=True
                )

                forecast_fig = px.line(
                    forecast_chart.melt(
                        id_vars=["Month"],
                        value_vars=[
                            "Actual Retail Price",
                            "3-Month MA Forecast"
                        ],
                        var_name="Price Type",
                        value_name="Retail Price"
                    ).dropna(),
                    x="Month",
                    y="Retail Price",
                    color="Price Type",
                    markers=True,
                    title="Actual Prices and 3-Month Moving Average Forecast"
                )

                forecast_fig.update_layout(
                    xaxis_title="Month",
                    yaxis_title="Retail Price",
                    hovermode="x unified"
                )

                st.caption(
                    "The final forecast point represents the estimated price "
                    "for the next month. Earlier forecast points are historical "
                    "one-month-ahead backtesting estimates."
                )

                st.info(
                    "Forecasting method: simple three-month moving average. "
                    "Backtesting MAE and MAPE measure historical forecast errors. "
                    "Lower error values indicate better historical accuracy. "
                    "Forecasts are estimates, not actual PSA observations."
                )

            else:
                st.warning(
                    "A forecast cannot be generated because the selected "
                    "commodity does not have three consecutive monthly "
                    "price observations at the end of its available history."
                )

            # -----------------------------------------
            # MONITORING PRIORITY ASSESSMENT
            # -----------------------------------------

            st.divider()
            st.subheader("Monitoring Priority Assessment")

            if not selected_priority.empty:
                priority_row = selected_priority.iloc[0]

                score = priority_row["Monitoring Priority Score"]
                rank = int(priority_row["Priority Rank"])

                col1, col2 = st.columns(2)

                col1.metric("Monitoring Priority Score", f"{score:.2f}/100")
                col2.metric("Priority Rank", f"{rank} of {len(priorities)}")

                st.write(
                    f"**Assessment:** {selected_commodity} is ranked "
                    f"number {rank} among the {len(priorities)} monitored commodities "
                    f"based on the project's proposed monitoring priority formula."
                )

                with st.expander("View scoring components"):
                    component_columns = [
                        "Overall Increase Score",
                        "Recent Increase Score",
                        "Variability Score"
                    ]

                    for column in component_columns:
                        if column in priority_row.index:
                            st.write(
                                f"**{column}:** {priority_row[column]:.2f}/100"
                            )

                    st.write(
                        "Formula: (Overall Increase × 40%) + "
                        "(Recent Increase × 30%) + "
                        "(Price Variability × 30%)."
                    )

            else:
                st.warning("Priority assessment is unavailable for this commodity.")

            # -----------------------------------------
            # DECISION SUPPORT RECOMMENDATIONS
            # -----------------------------------------

            st.divider()
            st.subheader("Decision Support Recommendations")

            if not selected_priority.empty:

                priority_row = selected_priority.iloc[0]

                overall_score = priority_row["Overall Increase Score"]
                recent_score = priority_row["Recent Increase Score"]
                variability_score = priority_row["Variability Score"]

                recommendations = []

                if overall_score >= 50:
                    recommendations.append(
                        "Review the commodity's long-term price increase "
                        "and consider maintaining closer routine monitoring."
                    )

                if recent_score >= 50:
                    recommendations.append(
                        "Examine recent price movements more frequently "
                        "to determine whether the increase continues."
                    )

                if variability_score >= 50:
                    recommendations.append(
                        "Pay attention to historical price fluctuations "
                        "and review additional monthly observations."
                    )

                if not recommendations:
                    recommendations.append(
                        "Continue routine price monitoring and review "
                        "the commodity periodically for significant changes."
                    )

                st.markdown("**Suggested monitoring actions:**")

                for recommendation in recommendations:
                    st.markdown(f"- {recommendation}")

                st.info(
                    "These suggestions are generated from the project's "
                    "monitoring priority indicators. They support human "
                    "decision-making and do not automatically determine "
                    "government price-control or policy actions."
                )

            # -----------------------------------------
            # ALL COMMODITIES RANKING
            # -----------------------------------------

            st.divider()
            st.subheader("All Commodities: Monitoring Priority Ranking")

            if not priorities.empty:
                ranking = priorities.sort_values(
                    "Monitoring Priority Score",
                    ascending=True
                )

                ranking_chart = px.bar(
                    ranking,
                    x="Monitoring Priority Score",
                    y="Commodity",
                    orientation="h",
                    text="Monitoring Priority Score",
                    title="Commodity Monitoring Priority Comparison",
                    labels={
                        "Monitoring Priority Score": "Priority Score (0–100)",
                        "Commodity": "Food Commodity"
                    }
                )

                ranking_chart.update_traces(
                    texttemplate="%{text:.2f}",
                    textposition="outside",
                    cliponaxis=False
                )

                ranking_chart.update_layout(
                    xaxis_title="Priority Score (0–100)",
                    yaxis_title="Commodity",
                    xaxis_range=[0, 100],
                    yaxis=dict(categoryorder="total ascending"),
                    height=max(450, len(priorities) * 45)
                )

                st.plotly_chart(ranking_chart, use_container_width=True)

                st.dataframe(
                    priorities[
                        [
                            "Priority Rank",
                            "Commodity",
                            "Monitoring Priority Score"
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

            # -----------------------------------------
            # DATA TABLE
            # -----------------------------------------

            st.divider()
            st.subheader("Filtered Price Records")

            display_data = filtered[
                ["Geolocation", "Commodity", "Period", "Retail Price"]
            ].copy()

            display_data["Period"] = display_data["Period"].dt.strftime("%B %Y")

            st.dataframe(
                display_data,
                use_container_width=True,
                hide_index=True
            )

            # -----------------------------------------
            # DOWNLOAD REPORTS
            # -----------------------------------------

            st.subheader("Download Reports")

            col1, col2 = st.columns(2)

            with col1:
                price_csv = filtered.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Filtered Price Records",
                    data=price_csv,
                    file_name=f"{selected_commodity}_price_records.csv",
                    mime="text/csv"
                )

            with col2:
                priority_csv = priorities.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Priority Rankings",
                    data=priority_csv,
                    file_name="commodity_priority_rankings.csv",
                    mime="text/csv"
                )

            # -----------------------------------------
            # METHODOLOGY AND LIMITATIONS
            # -----------------------------------------

            with st.expander("Methodology and Data Limitations"):
                st.markdown("""
                **Data source:** Philippine Statistics Authority (PSA) retail price
                datasets used in this project.

                **Coverage:** Selected food commodities, January 2020 to
                November 2026 (or updated range if CSV data is imported), subject to data availability.

                **Comparison period for priority indicators:** Common comparison
                period across monitored commodities (January 2020 to October 2026
                for the baseline nine commodities).

                **Priority formula:**
                - Overall price increase: 40%
                - Recent three-month price increase: 30%
                - Price variability (CV): 30%

                Negative price changes are assigned zero increase scores before
                normalization. The scores are relative to the selected commodities
                and are not official government classifications.

                **Limitations:**
                - Data represent national-level observations, not individual cities
                  or municipalities.
                - Bangus has no November 2026 observation in the baseline dataset.
                - The priority score supports monitoring decisions and does not
                  establish the causes of price changes.
                - The prototype includes a simple one-month-ahead forecast using
                  a three-month moving average. Forecasts are estimates and may
                  not reflect actual future market prices.
                - Forecast accuracy is evaluated using historical backtesting
                  with Mean Absolute Error (MAE) and Mean Absolute Percentage
                  Error (MAPE).
                - Interpret prices using the original PSA unit and methodology.
                """)

            # -----------------------------------------
            # SYSTEM INFORMATION
            # -----------------------------------------

            st.divider()

            with st.expander("About This Decision Support System"):
                st.markdown("""
                ### Project Overview

                The Philippine Food Commodity Price Monitoring DSS is an
                academic prototype designed to analyze historical retail
                prices of selected food commodities in the Philippines.

                ### Dataset Coverage
                - Selected food commodities (nine baseline PSA commodities, expandable via CSV import)
                - Monthly national-level retail price observations
                - Publicly available PSA data

                ### Decision Support Purpose

                The system identifies commodities that may require closer
                monitoring based on:
                - Overall price increase (40%)
                - Recent three-month price movement (30%)
                - Historical price variability (30%)

                ### Responsible Use

                The monitoring priority score is a project-defined
                analytical measure, not an official government classification.

                The system also provides a simple one-month-ahead
                three-month moving average forecast. Forecast results
                are estimates and should not be treated as actual PSA
                prices or guaranteed future market prices.

                All outputs support human decision-making and do not
                automatically determine government policy actions.
                """)


# =========================================
# TAB 2: CSV IMPORT & MATCHING
# =========================================

with tab_import:
    st.subheader("Import CSV & Match Against Existing Dataset")
    st.write(
        "Upload one or more CSV files to automatically match and compare their records "
        "against the existing dataset (`food_commodity_prices_clean.csv`). "
        "Uploading runs in **Compare / Audit Mode** by default—nothing is modified unless "
        "you explicitly choose to preview in this session or save permanently."
    )

    with st.expander("Supported CSV Formats & Sample Template"):
        st.markdown(
            """
            The importer **auto-detects** both formats:
            1. **PSA Raw Wide Format** *(same layout as `RICE-JAN2020-2026NOV.csv`)*:
               - Optional title/blank rows followed by header row: `Geolocation, Commodity, 2020 January, 2020 February, ...`
               - Supports single or multiple commodity rows in one file.
            2. **Clean Long Table Format** *(same layout as `food_commodity_prices_clean.csv`)*:
               - Required columns: `Commodity` (or `Item`/`Product`), `Period` (or `Date`/`Month`, or separate `Year` + `Month`), and `Retail Price` (or `Price`).
               - Optional columns: `Geolocation`, `PSA Commodity Label`, `Source File`.
            """
        )
        st.download_button(
            label="Download Sample Clean CSV Template",
            data=build_sample_long_csv().encode("utf-8"),
            file_name="sample_commodity_import.csv",
            mime="text/csv",
            key="download_sample_template",
        )

    upload_col, tol_col = st.columns([3, 1])
    with upload_col:
        uploaded_files = st.file_uploader(
            "Upload CSV file(s) to match",
            type=["csv"],
            accept_multiple_files=True,
            help="Upload PSA raw wide-format CSVs, clean long-format CSVs, or a mix of both.",
        )
    with tol_col:
        price_tolerance = st.number_input(
            "Exact Match Tolerance",
            min_value=0.0,
            max_value=10.0,
            value=0.01,
            step=0.01,
            format="%.2f",
            help="Price differences within this threshold count as Exact Matches.",
        )

    if uploaded_files:
        parse_results = []
        parse_errors = []

        for uploaded_file in uploaded_files:
            try:
                result = parse_uploaded_csv(uploaded_file.getvalue(), uploaded_file.name)
                parse_results.append(result)
            except Exception as exc:
                parse_errors.append(f"**{uploaded_file.name}:** {exc}")

        for err in parse_errors:
            st.error(err)

        if parse_results:
            # File parsing overview
            st.markdown("#### 1. Uploaded File Summary")
            file_summary_rows = [
                {
                    "File Name": r.filename,
                    "Detected Format": r.detected_format,
                    "Valid Records Parsed": r.total_rows_parsed,
                    "Missing Cells Skipped": r.missing_or_blank_skipped,
                    "Invalid Rows Skipped": r.invalid_rows_skipped,
                }
                for r in parse_results
            ]
            st.dataframe(pd.DataFrame(file_summary_rows), use_container_width=True, hide_index=True)

            all_warnings = [w for r in parse_results for w in r.warnings]
            if all_warnings:
                with st.expander(f"Parsing Notes ({len(all_warnings)})"):
                    for w in all_warnings:
                        st.caption(f"- {w}")

            combined_upload = pd.concat([r.records for r in parse_results], ignore_index=True)

            # Initial auto-match to build mapping choices
            initial_summary = compare_datasets(
                combined_upload,
                base_prices,
                price_tolerance=price_tolerance,
            )

            # Step 2: Commodity mapping table + optional manual override
            st.markdown("#### 2. Commodity Matching")
            existing_commodity_options = sorted(base_prices["Commodity"].unique())
            mapping_overrides = {}

            with st.expander("Adjust Commodity Mappings (Optional)", expanded=False):
                st.caption(
                    "Override how an uploaded commodity label matches an existing commodity, "
                    "or keep it as a separate new commodity."
                )
                dropdown_options = ["Keep as New Commodity"] + existing_commodity_options

                for idx, mrow in initial_summary.commodity_mapping_df.iterrows():
                    up_label = mrow["Uploaded Commodity"]
                    if mrow["Is New Commodity"]:
                        default_choice = "Keep as New Commodity"
                    else:
                        default_choice = mrow["Matched Commodity"]

                    default_index = (
                        dropdown_options.index(default_choice)
                        if default_choice in dropdown_options
                        else 0
                    )

                    chosen = st.selectbox(
                        f"Uploaded label: `{up_label}` ({mrow['Match Method']})",
                        options=dropdown_options,
                        index=default_index,
                        key=f"map_override_{idx}_{up_label}",
                    )
                    if chosen == "Keep as New Commodity":
                        mapping_overrides[up_label] = "__NEW__"
                    else:
                        mapping_overrides[up_label] = chosen

            # Run final comparison with any user overrides applied
            match_summary = compare_datasets(
                combined_upload,
                base_prices,
                mapping_overrides=mapping_overrides if mapping_overrides else None,
                price_tolerance=price_tolerance,
            )

            mapping_display = match_summary.commodity_mapping_df.copy()
            mapping_display["Confidence (%)"] = mapping_display["Confidence"].map(
                lambda x: f"{x:.1f}%" if x > 0 else "—"
            )
            mapping_display["Classification"] = mapping_display["Is New Commodity"].map(
                lambda is_new: "New Commodity" if is_new else "Matched Existing"
            )
            st.dataframe(
                mapping_display[
                    [
                        "Uploaded Commodity",
                        "Matched Commodity",
                        "Classification",
                        "Match Method",
                        "Confidence (%)",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            # Step 3: Compare / Audit KPIs
            st.divider()
            st.markdown("#### 3. Compare & Audit Summary")
            st.caption(
                "Comparing uploaded CSV record(s) against the saved dataset "
                f"(`food_commodity_prices_clean.csv`: {len(base_prices):,} records across "
                f"{base_prices['Commodity'].nunique()} commodities)."
            )

            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Uploaded Records", f"{match_summary.uploaded_records:,}")
            kpi2.metric(
                "Matched in Existing Data",
                f"{match_summary.matched_records:,}",
                delta=f"{match_summary.match_rate_pct:.1f}% of upload",
                delta_color="off",
            )
            kpi3.metric(
                "Exact Matches",
                f"{match_summary.exact_matches:,}",
                delta=(
                    f"{match_summary.exact_agreement_pct:.1f}% of matched"
                    if match_summary.matched_records > 0
                    else None
                ),
                delta_color="off",
            )
            kpi4.metric(
                "Price Differences",
                f"{match_summary.price_differences:,}",
                delta=(
                    f"Max diff: {match_summary.max_abs_diff:,.2f}"
                    if match_summary.max_abs_diff is not None
                    else "No discrepancies"
                ),
                delta_color="inverse" if match_summary.price_differences > 0 else "off",
            )

            kpi5, kpi6, kpi7 = st.columns(3)
            kpi5.metric("New Periods (Existing Commodity)", f"{match_summary.new_period_records:,}")
            kpi6.metric("New Commodity Records", f"{match_summary.new_commodity_records:,}")
            kpi7.metric("Existing Only (Missing in Upload)", f"{match_summary.existing_only_records:,}")

            # Step 4: Visual Price Comparison (when matched commodities exist)
            comp_df = match_summary.comparison_df
            comparable_rows = comp_df[
                comp_df["Match Status"].isin(["Exact Match", "Price Difference"])
            ]

            if not comparable_rows.empty:
                st.divider()
                st.markdown("#### 4. Visual Comparison: Existing vs. Uploaded Prices")
                matched_commodities = sorted(comparable_rows["Commodity"].unique())
                chart_commodity = st.selectbox(
                    "Select matched commodity to compare",
                    options=matched_commodities,
                    key="audit_chart_commodity",
                )

                chart_subset = comp_df[comp_df["Commodity"] == chart_commodity].sort_values("Period")
                chart_long = chart_subset.melt(
                    id_vars=["Period"],
                    value_vars=["Existing Price", "Uploaded Price"],
                    var_name="Dataset",
                    value_name="Retail Price",
                ).dropna(subset=["Retail Price"])

                compare_fig = px.line(
                    chart_long,
                    x="Period",
                    y="Retail Price",
                    color="Dataset",
                    markers=True,
                    title=f"Existing vs. Uploaded Price Comparison: {chart_commodity}",
                )
                compare_fig.update_layout(
                    xaxis_title="Month",
                    yaxis_title="Retail Price",
                    hovermode="x unified",
                )
                st.plotly_chart(compare_fig, use_container_width=True)

            # Step 5: Filterable Detailed Audit Table + Report Download
            st.divider()
            st.markdown("#### 5. Detailed Record-by-Record Match Report")

            all_statuses_order = [
                "Price Difference",
                "New Record (New Period)",
                "New Record (New Commodity)",
                "Exact Match",
                "Existing Only (Missing in Upload)",
            ]
            available_statuses = [
                s for s in all_statuses_order if s in comp_df["Match Status"].values
            ]

            # Default filter prioritizes uploaded records (matches, diffs, new); include Existing Only too if small
            default_statuses = [
                s for s in available_statuses if s != "Existing Only (Missing in Upload)"
            ] or available_statuses

            filter_col1, filter_col2 = st.columns(2)
            with filter_col1:
                selected_statuses = st.multiselect(
                    "Filter by Match Status",
                    options=available_statuses,
                    default=default_statuses,
                    key="audit_status_filter",
                )
            with filter_col2:
                audit_commodities = sorted(comp_df["Commodity"].unique())
                selected_audit_commodities = st.multiselect(
                    "Filter by Commodity",
                    options=audit_commodities,
                    default=audit_commodities,
                    key="audit_commodity_filter",
                )

            filtered_comp = comp_df[
                comp_df["Match Status"].isin(selected_statuses)
                & comp_df["Commodity"].isin(selected_audit_commodities)
            ].copy()

            if filtered_comp.empty:
                st.info("No records match the current audit filters.")
            else:
                display_comp = filtered_comp.copy()
                display_comp["Period"] = display_comp["Period"].dt.strftime("%B %Y")

                st.dataframe(
                    display_comp[
                        [
                            "Match Status",
                            "Commodity",
                            "Uploaded Commodity",
                            "Period",
                            "Existing Price",
                            "Uploaded Price",
                            "Price Difference",
                            "Difference (%)",
                            "Uploaded Source",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            # Download complete audit report
            audit_export = comp_df.copy()
            audit_export["Period"] = audit_export["Period"].dt.strftime("%Y-%m-%d")
            st.download_button(
                label="Download Full Match & Audit Report (CSV)",
                data=audit_export.to_csv(index=False).encode("utf-8"),
                file_name="csv_match_audit_report.csv",
                mime="text/csv",
                key="download_audit_report",
            )

            # Step 6: Optional Preview or Permanent Save
            st.divider()
            st.markdown("#### 6. Optional: Apply Imported Data to the System")
            st.write(
                "Your existing dataset has **not** been modified. If you want to use these "
                "matched/new records in the dashboard, choose a merge rule below and either "
                "**preview in this session** or **save permanently to the project CSV files**."
            )

            merge_mode_label = st.radio(
                "Merge rule when applying imported records",
                options=[
                    "Update existing prices & add new records (Upsert)",
                    "Add new records only (Keep all existing prices unchanged)",
                ],
                index=0,
                key="merge_strategy_radio",
            )
            merge_strategy = "upsert" if merge_mode_label.startswith("Update") else "add_only"

            records_to_add = match_summary.new_period_records + match_summary.new_commodity_records
            records_to_update = match_summary.price_differences if merge_strategy == "upsert" else 0
            has_changes = (records_to_add + records_to_update) > 0

            if has_changes:
                st.info(
                    f"With the selected merge rule: **{records_to_update:,}** existing record(s) "
                    f"would be updated and **{records_to_add:,}** new record(s) would be added. "
                    "Indicators and monitoring priority rankings will be recalculated automatically."
                )
            else:
                st.success(
                    "All uploaded records already match the existing dataset under the selected rule "
                    "(0 updates, 0 new records)."
                )

            action_col1, action_col2 = st.columns(2)

            with action_col1:
                if st.button(
                    "👁️ Preview Merged Data in Current Session",
                    type="secondary",
                    use_container_width=True,
                    disabled=not has_changes,
                    key="btn_preview_merge",
                ):
                    merged_prices = merge_datasets(
                        base_prices,
                        match_summary.mapped_upload_df,
                        strategy=merge_strategy,
                    )
                    new_indicators, new_priorities, period_note = recalculate_indicators_and_priorities(
                        merged_prices
                    )
                    st.session_state["preview_active"] = True
                    st.session_state["preview_prices"] = merged_prices
                    st.session_state["preview_indicators"] = new_indicators
                    st.session_state["preview_priorities"] = new_priorities
                    st.session_state["preview_period_note"] = period_note
                    st.session_state["preview_summary_text"] = (
                        f"{records_to_update} updated, {records_to_add} added"
                    )
                    st.session_state["flash_message"] = (
                        f"Session preview activated ({records_to_update} updated, {records_to_add} added). "
                        "Switch to the Monitoring Dashboard tab to explore the updated charts and rankings."
                    )
                    st.rerun()

            with action_col2:
                confirm_permanent = st.checkbox(
                    "Confirm permanent save to project CSV files (an original backup is created automatically)",
                    value=False,
                    key="confirm_permanent_save",
                    disabled=not has_changes,
                )
                if st.button(
                    "💾 Save Permanently to Project CSVs",
                    type="primary",
                    use_container_width=True,
                    disabled=(not has_changes) or (not confirm_permanent),
                    key="btn_permanent_save",
                ):
                    merged_prices = merge_datasets(
                        base_prices,
                        match_summary.mapped_upload_df,
                        strategy=merge_strategy,
                    )
                    new_indicators, new_priorities, _ = recalculate_indicators_and_priorities(
                        merged_prices
                    )
                    try:
                        save_merged_dataset_permanently(
                            merged_prices,
                            new_indicators,
                            new_priorities,
                        )
                    except PermissionError as err:
                        st.error(
                            f"{err} You can also use **Preview Merged Data in Current Session** "
                            "while the file is open."
                        )
                    else:
                        _reset_session_preview()
                        load_data.clear()
                        st.session_state["flash_message"] = (
                            f"Saved permanently ({records_to_update} updated, {records_to_add} added) "
                            "and recalculated commodity indicators and monitoring priorities."
                        )
                        st.rerun()

    # Always-accessible Session Reset & Backup Restore controls
    st.divider()
    st.markdown("#### Dataset Reset & Backup Controls")
    ctrl_col1, ctrl_col2 = st.columns(2)

    with ctrl_col1:
        if preview_active:
            if st.button(
                "🔄 Reset Session Preview to Saved Dataset",
                use_container_width=True,
                key="tab_reset_preview",
            ):
                _reset_session_preview()
                st.session_state["flash_message"] = "Session preview cleared. Showing saved project CSVs."
                st.rerun()
        else:
            st.caption("No active session preview. Dashboard is currently reading saved CSV files.")

    with ctrl_col2:
        if has_original_backup():
            confirm_restore = st.checkbox(
                "Confirm restoring original baseline CSV files",
                value=False,
                key="confirm_restore_backup",
            )
            if st.button(
                "↩️ Restore Original Baseline CSVs",
                use_container_width=True,
                disabled=not confirm_restore,
                key="btn_restore_backup",
            ):
                try:
                    restored = restore_original_backup()
                except PermissionError as err:
                    st.error(str(err))
                else:
                    if restored:
                        _reset_session_preview()
                        load_data.clear()
                        st.session_state["flash_message"] = (
                            "Original baseline CSV files have been restored."
                        )
                        st.rerun()
        else:
            st.caption(
                "Original dataset is intact. A backup will be created automatically before any permanent save."
            )

st.caption(
    "Academic Decision Support System Prototype | "
    "Philippine Food Commodity Price Monitoring"
)
