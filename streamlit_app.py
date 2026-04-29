from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except ModuleNotFoundError:
    px = None

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from rent_price_prediction import DATA_PATH, build_training_bundle, predict_rent

st.set_page_config(
    page_title="Rent Price Prediction Studio",
    layout="wide",
)


def format_inr(value: float) -> str:
    return f"INR {value:,.0f}"


@st.cache_resource(show_spinner="Loading dataset and training the model...")
def load_bundle():
    return build_training_bundle(str(DATA_PATH))


def build_filtered_view(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Dashboard Filters")
    cities = sorted(df["city"].unique())
    selected_cities = st.sidebar.multiselect("City", options=cities, default=cities)

    bhk_values = sorted(df["bhk"].astype(int).unique().tolist())
    selected_bhk = st.sidebar.multiselect("BHK", options=bhk_values, default=bhk_values)

    furnishing_options = sorted(df["furnishing_status"].unique().tolist())
    selected_furnishing = st.sidebar.multiselect(
        "Furnishing Status",
        options=furnishing_options,
        default=furnishing_options,
    )

    filtered = df[
        df["city"].isin(selected_cities)
        & df["bhk"].astype(int).isin(selected_bhk)
        & df["furnishing_status"].isin(selected_furnishing)
    ].copy()
    return filtered


def render_overview(filtered_df: pd.DataFrame, metrics: dict[str, float]) -> None:
    st.subheader("Portfolio Snapshot")
    metric_columns = st.columns(5)
    metric_columns[0].metric("Listings", f"{len(filtered_df):,}")
    metric_columns[1].metric("Average Rent", format_inr(filtered_df["rent"].mean()))
    metric_columns[2].metric("Median Rent", format_inr(filtered_df["rent"].median()))
    metric_columns[3].metric("Average Size", f"{filtered_df['size'].mean():,.0f} sq ft")
    metric_columns[4].metric("Model RMSE", format_inr(metrics["rmse"]))


def render_analytics(filtered_df: pd.DataFrame) -> None:
    st.subheader("Visual Analytics")

    if px is None:
        st.info("Plotly is not installed for the current Python interpreter, so simplified charts are shown.")
        render_analytics_fallback(filtered_df)
        return

    chart_left, chart_right = st.columns(2)
    with chart_left:
        rent_distribution = px.histogram(
            filtered_df,
            x="rent",
            nbins=40,
            color="city",
            title="Rent Distribution by City",
            labels={"rent": "Monthly Rent (INR)", "count": "Listings"},
        )
        st.plotly_chart(rent_distribution, use_container_width=True)

    with chart_right:
        city_summary = (
            filtered_df.groupby("city", as_index=False)
            .agg(average_rent=("rent", "mean"))
            .sort_values("average_rent", ascending=False)
        )
        city_bar = px.bar(
            city_summary,
            x="city",
            y="average_rent",
            color="city",
            title="Average Rent by City",
            labels={"average_rent": "Average Rent (INR)", "city": "City"},
        )
        st.plotly_chart(city_bar, use_container_width=True)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        size_scatter = px.scatter(
            filtered_df,
            x="size",
            y="rent",
            color="furnishing_status",
            size="bathroom",
            hover_data=["city", "area_locality", "bhk"],
            title="Size vs Rent",
            labels={"size": "Size (sq ft)", "rent": "Monthly Rent (INR)"},
        )
        st.plotly_chart(size_scatter, use_container_width=True)

    with chart_right:
        bhk_summary = (
            filtered_df.groupby("bhk", as_index=False)
            .agg(median_rent=("rent", "median"))
            .sort_values("bhk")
        )
        bhk_bar = px.bar(
            bhk_summary,
            x="bhk",
            y="median_rent",
            color="bhk",
            title="Median Rent by BHK",
            labels={"bhk": "BHK", "median_rent": "Median Rent (INR)"},
        )
        st.plotly_chart(bhk_bar, use_container_width=True)

    heatmap_columns = ["rent", "size", "bhk", "bathroom", "current_floor", "total_floors", "listing_age_days"]
    correlation = filtered_df[heatmap_columns].corr(numeric_only=True)
    heatmap = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Correlation Heatmap",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(heatmap, use_container_width=True)


def render_analytics_fallback(filtered_df: pd.DataFrame) -> None:
    chart_left, chart_right = st.columns(2)
    with chart_left:
        rent_bins = pd.cut(filtered_df["rent"], bins=20)
        rent_distribution = (
            filtered_df.assign(rent_range=rent_bins)
            .groupby("rent_range", observed=False)
            .size()
            .rename("Listings")
        )
        rent_distribution.index = rent_distribution.index.astype(str)
        st.caption("Rent Distribution")
        st.bar_chart(rent_distribution)

    with chart_right:
        city_summary = (
            filtered_df.groupby("city")["rent"]
            .mean()
            .sort_values(ascending=False)
            .rename("Average Rent (INR)")
        )
        st.caption("Average Rent by City")
        st.bar_chart(city_summary)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        scatter_data = filtered_df.rename(
            columns={
                "size": "Size (sq ft)",
                "rent": "Monthly Rent (INR)",
                "bathroom": "Bathrooms",
            }
        )
        st.caption("Size vs Rent")
        st.scatter_chart(
            scatter_data,
            x="Size (sq ft)",
            y="Monthly Rent (INR)",
            size="Bathrooms",
        )

    with chart_right:
        bhk_summary = (
            filtered_df.groupby("bhk")["rent"]
            .median()
            .sort_index()
            .rename("Median Rent (INR)")
        )
        st.caption("Median Rent by BHK")
        st.bar_chart(bhk_summary)

    heatmap_columns = ["rent", "size", "bhk", "bathroom", "current_floor", "total_floors", "listing_age_days"]
    correlation = filtered_df[heatmap_columns].corr(numeric_only=True).round(2)
    st.caption("Correlation Matrix")
    st.dataframe(correlation, use_container_width=True)


def render_prediction(bundle) -> None:
    st.subheader("Rent Estimator")
    st.caption("Use the form below to estimate monthly rent for a listing similar to the Kaggle data.")

    city_options = sorted(bundle.prepared_data["city"].unique().tolist())
    area_type_options = sorted(bundle.prepared_data["area_type"].unique().tolist())
    furnishing_options = sorted(bundle.prepared_data["furnishing_status"].unique().tolist())
    tenant_options = sorted(bundle.prepared_data["tenant_preferred"].unique().tolist())
    contact_options = sorted(bundle.prepared_data["point_of_contact"].unique().tolist())

    with st.form("prediction_form"):
        form_left, form_right = st.columns(2)

        with form_left:
            city = st.selectbox("City", options=city_options)
            locality = st.selectbox("Area Locality", options=bundle.locality_options_by_city[city])
            bhk = st.slider("BHK", min_value=1, max_value=6, value=2)
            size = st.number_input("Size (sq ft)", min_value=100, max_value=10000, value=900, step=50)
            bathroom = st.slider("Bathrooms", min_value=1, max_value=10, value=2)

        with form_right:
            current_floor = st.number_input("Current Floor", min_value=-2, max_value=80, value=bundle.defaults["current_floor"], step=1)
            total_floors = st.number_input("Total Floors", min_value=0, max_value=100, value=bundle.defaults["total_floors"], step=1)
            area_type = st.selectbox("Area Type", options=area_type_options)
            furnishing_status = st.selectbox("Furnishing Status", options=furnishing_options)
            tenant_preferred = st.selectbox("Tenant Preferred", options=tenant_options)
            point_of_contact = st.selectbox("Point of Contact", options=contact_options)

        submitted = st.form_submit_button("Predict Rent")

    if submitted:
        payload = {
            "city": city,
            "area_locality": locality,
            "bhk": bhk,
            "size": size,
            "bathroom": bathroom,
            "current_floor": current_floor,
            "total_floors": max(total_floors, current_floor),
            "listing_age_days": bundle.defaults["listing_age_days"],
            "posted_month": bundle.defaults["posted_month"],
            "area_type": area_type,
            "furnishing_status": furnishing_status,
            "tenant_preferred": tenant_preferred,
            "point_of_contact": point_of_contact,
        }

        prediction = predict_rent(bundle, payload)
        rmse = bundle.metrics["rmse"]

        result_columns = st.columns(3)
        result_columns[0].metric("Predicted Rent", format_inr(prediction))
        result_columns[1].metric("Typical Range", f"{format_inr(max(prediction - rmse, 0))} - {format_inr(prediction + rmse)}")
        result_columns[2].metric("Model R2", f"{bundle.metrics['r2']:.2f}")

        st.success("Prediction ready. Adjust the inputs to compare different listing profiles.")


def render_dataset_preview(filtered_df: pd.DataFrame) -> None:
    st.subheader("Dataset Preview")
    display_columns = [
        "posted_on",
        "city",
        "area_locality",
        "bhk",
        "size",
        "bathroom",
        "furnishing_status",
        "tenant_preferred",
        "rent",
    ]
    preview = filtered_df[display_columns].rename(
        columns={
            "posted_on": "Posted On",
            "city": "City",
            "area_locality": "Area Locality",
            "bhk": "BHK",
            "size": "Size (sq ft)",
            "bathroom": "Bathrooms",
            "furnishing_status": "Furnishing Status",
            "tenant_preferred": "Tenant Preferred",
            "rent": "Rent (INR)",
        }
    )
    st.dataframe(preview.head(100), use_container_width=True, hide_index=True)


def main() -> None:
    bundle = load_bundle()
    filtered_df = build_filtered_view(bundle.prepared_data)

    st.title("Rent Price Prediction Studio")
    st.write(
        "Explore rental market trends from the Kaggle House Rent dataset and estimate monthly rent with a simple machine learning model."
    )
    st.info("Local app URL after launch: `http://localhost:8501`")

    if filtered_df.empty:
        st.warning("No records match the current filters. Update the sidebar filters to continue.")
        return

    render_overview(filtered_df, bundle.metrics)

    dashboard_tab, predictor_tab, data_tab = st.tabs(
        ["Analytics Dashboard", "Prediction Tool", "Dataset Explorer"]
    )

    with dashboard_tab:
        render_analytics(filtered_df)

    with predictor_tab:
        render_prediction(bundle)

    with data_tab:
        render_dataset_preview(filtered_df)

    st.caption(
        "Dataset source: Kaggle - House Rent Prediction Dataset by Sourav Banerjee. File included locally at data/House_Rent_Dataset.csv."
    )


if __name__ == "__main__":
    main()
