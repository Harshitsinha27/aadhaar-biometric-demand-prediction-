import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Aadhaar Biometric Demand Prediction",
    page_icon="📊",
    layout="wide"
)

import pandas as pd

url = "https://drive.google.com/uc?export=download&id=1Ofxz3mmtymb2tHDWZjwHDPP1_hfdm7e-"

df = pd.read_csv(url)

# ---------- Cached loaders (avoid re-reading file/model on every rerun) ----------
@st.cache_data
def load_data():
    return pd.read_csv("data/aadhaar_biometric_final.csv")


@st.cache_resource
def load_model_and_encoders():
    model = joblib.load("model.pkl")
    state_encoder = joblib.load("state_encoder.pkl")
    district_encoder = joblib.load("district_encoder.pkl")
    return model, state_encoder, district_encoder


try:
    df = load_data()
    model, state_encoder, district_encoder = load_model_and_encoders()
except FileNotFoundError as e:
    st.error(f"Required file not found: {e}. Make sure data/aadhaar_biometric_final.csv, "
             f"model.pkl, state_encoder.pkl and district_encoder.pkl are in place.")
    st.stop()


# ---------- Title ----------
st.title("📊 Aadhaar Biometric Demand Prediction")
st.write("Predict future Aadhaar biometric update demand.")

st.markdown("---")

# ---------- About ----------
st.subheader("About the Project")
st.write("""
This project predicts the demand for Aadhaar biometric updates using a
Random Forest Machine Learning model.

**Features Used:**
- State
- District
- Pincode
- Month

**Model Used:**
- Random Forest Regressor
- Prediction Accuracy: ~87%
""")

st.markdown("---")

# ---------- Dashboard Summary ----------
st.subheader("📌 Dashboard Summary")

col1, col2, col3 = st.columns(3)
col1.metric("Total States", df["state"].nunique())
col2.metric("Total Districts", df["district"].nunique())
col3.metric("Total Records", len(df))

st.subheader("📋 Dataset Preview")
st.dataframe(df.head(10))

st.subheader("📊 Dataset Statistics")
st.write(df.describe())

st.markdown("---")
st.markdown("### Developed by Harshit Sinha")
st.markdown("**Project:** Aadhaar Biometric Demand Prediction")
st.markdown("**Technology:** Python | Streamlit | Machine Learning | Random Forest")
st.markdown("---")


# ---------- Sidebar: Prediction Panel ----------
st.sidebar.title("📋 Prediction Panel")
st.sidebar.markdown("Enter the details below")

st.subheader("🔍 Selected Location")

states = sorted(df["state"].unique())
state = st.sidebar.selectbox("Select State", states)

districts = sorted(df[df["state"] == state]["district"].unique())
district = st.sidebar.selectbox("Select District", districts)

months = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

month_name = st.sidebar.selectbox("Select Month", list(months.keys()))
month = months[month_name]

pincode = st.sidebar.number_input(
    "Enter Pincode", min_value=100000, max_value=999999, value=530001
)

# ---------- Prediction ----------
# Prediction is stored in session_state so it survives the rerun that
# happens when the download button is clicked afterwards.
if st.sidebar.button("Predict"):
    try:
        state_encoded = state_encoder.transform([state])[0]
        district_encoded = district_encoder.transform([district])[0]

        prediction = model.predict([[state_encoded, district_encoded, pincode, month]])[0]

        st.session_state["prediction"] = prediction
        st.session_state["pred_inputs"] = {
            "State": state,
            "District": district,
            "Pincode": pincode,
            "Month": month_name,
        }
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# Only show results if a prediction has been made at some point in this session
if "prediction" in st.session_state:
    prediction = st.session_state["prediction"]
    inputs = st.session_state["pred_inputs"]

    st.header("Prediction Result")

    pred_col, gauge_col = st.columns([1, 1.4])

    with pred_col:
        st.metric(label="Predicted Aadhaar Biometric Updates", value=int(prediction))

        if prediction < 500:
            st.success("🟢 Demand Level: LOW")
        elif prediction < 1500:
            st.warning("🟡 Demand Level: MEDIUM")
        else:
            st.error("🔴 Demand Level: HIGH")

    with gauge_col:
        # Gauge chart gives an at-a-glance sense of where the prediction
        # sits relative to the low/medium/high bands.
        gauge_max = max(2000, int(prediction) + 300)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            number={"suffix": " updates"},
            title={"text": "Demand Meter"},
            gauge={
                "axis": {"range": [0, gauge_max]},
                "bar": {"color": "#2c3e50"},
                "steps": [
                    {"range": [0, 500], "color": "#a8e6a3"},
                    {"range": [500, 1500], "color": "#ffe08a"},
                    {"range": [1500, gauge_max], "color": "#ff9b9b"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.8,
                    "value": prediction,
                },
            },
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    # District trend vs state average across all months, for context around the prediction
    st.subheader(f"📈 {inputs['District']} — Monthly Trend vs {inputs['State']} Average")

    district_trend = (
        df[df["district"] == inputs["District"]]
        .groupby("month")["total_bio_updates"]
        .sum()
        .reset_index()
        .rename(columns={"total_bio_updates": inputs["District"]})
    )

    state_avg_trend = (
        df[df["state"] == inputs["State"]]
        .groupby("month")["total_bio_updates"]
        .mean()
        .reset_index()
        .rename(columns={"total_bio_updates": f"{inputs['State']} Avg (per district)"})
    )

    trend_merged = pd.merge(district_trend, state_avg_trend, on="month", how="outer").sort_values("month")

    fig_trend = px.line(
        trend_merged,
        x="month",
        y=[inputs["District"], f"{inputs['State']} Avg (per district)"],
        markers=True,
        title=f"{inputs['District']} vs {inputs['State']} Average by Month"
    )
    fig_trend.update_layout(legend_title_text="", yaxis_title="Total Bio Updates")
    st.plotly_chart(fig_trend, use_container_width=True)

    result = pd.DataFrame({
        "State": [inputs["State"]],
        "District": [inputs["District"]],
        "Pincode": [inputs["Pincode"]],
        "Month": [inputs["Month"]],
        "Predicted Updates": [int(prediction)]
    })

    st.download_button(
        label="📥 Download Prediction Report",
        data=result.to_csv(index=False),
        file_name="prediction_report.csv",
        mime="text/csv"
    )
else:
    st.info("Select your inputs in the sidebar and click **Predict** to see a result here.")

st.markdown("---")

# ---------- Charts ----------
st.header("State-wise Aadhaar Biometric Updates")

state_data = (
    df.groupby("state")["total_bio_updates"]
    .sum()
    .reset_index()
    .sort_values(by="total_bio_updates", ascending=False)
    .head(10)
)

fig = px.bar(
    state_data,
    x="state",
    y="total_bio_updates",
    color="total_bio_updates",
    text="total_bio_updates",
    title="Top 10 States by Aadhaar Biometric Updates"
)
st.plotly_chart(fig, use_container_width=True)


st.header("📈 Monthly Aadhaar Biometric Updates")

monthly_data = (
    df.groupby("month")["total_bio_updates"]
    .sum()
    .reset_index()
)

fig2 = px.line(
    monthly_data,
    x="month",
    y="total_bio_updates",
    markers=True,
    title="Monthly Aadhaar Biometric Updates"
)
st.plotly_chart(fig2, use_container_width=True)


st.header("🔥 Seasonal Demand Heatmap (Top States × Month)")

top_states = (
    df.groupby("state")["total_bio_updates"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .index
)

heatmap_data = (
    df[df["state"].isin(top_states)]
    .groupby(["state", "month"])["total_bio_updates"]
    .sum()
    .reset_index()
    .pivot(index="state", columns="month", values="total_bio_updates")
    .reindex(top_states)
)

fig_heatmap = px.imshow(
    heatmap_data,
    labels=dict(x="Month", y="State", color="Total Updates"),
    color_continuous_scale="YlOrRd",
    aspect="auto",
    title="Where and When Demand Peaks (Top 10 States)"
)
st.plotly_chart(fig_heatmap, use_container_width=True)

st.markdown("---")

st.header("🏙️ Top 10 Districts by Aadhaar Biometric Updates")

district_data = (
    df.groupby("district")["total_bio_updates"]
    .sum()
    .reset_index()
    .sort_values(by="total_bio_updates", ascending=False)
    .head(10)
)

fig3 = px.bar(
    district_data,
    x="district",
    y="total_bio_updates",
    color="total_bio_updates",
    text="total_bio_updates",
    title="Top 10 Districts"
)
st.plotly_chart(fig3, use_container_width=True)
