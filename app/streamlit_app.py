import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Maintenance Prédictive",
    layout="wide"
)

st.title("🛠️ Dashboard de Maintenance Prédictive")

@st.cache_data
def load_scores():
    return pd.read_parquet("data/results/scored.parquet")

@st.cache_data
def load_telemetry():
    return pd.read_parquet("data/processed/telemetry.parquet")

scores = load_scores()
telemetry = load_telemetry()

# Sélection machine
machine = st.selectbox(
    "Sélectionner une machine",
    sorted(scores.machineID.unique())
)

scores_m = scores[scores.machineID == machine]
telemetry_m = telemetry[telemetry.machineID == machine]

# Jointure score + capteurs
df = scores_m.merge(
    telemetry_m,
    on=["machineID", "datetime"],
    how="left"
).sort_values("datetime")

latest = df.iloc[-1]
risk = latest["risk_score"]

col1, col2 = st.columns(2)
col1.metric(
    "Probabilité de panne (24h)",
    f"{risk:.2%}"
)

if risk >= 0.5:
    col2.error("⚠️ Risque élevé – maintenance recommandée")
elif risk >= 0.2:
    col2.warning("🟠 Risque modéré – surveillance accrue")
else:
    col2.success("🟢 Risque faible")

st.subheader("📈 Évolution du risque")
st.line_chart(
    df.set_index("datetime")["risk_score"]
)

st.subheader("📊 Capteurs")
st.line_chart(
    df.set_index("datetime")[["volt", "rotate", "pressure", "vibration"]]
)

st.subheader("📋 Dernières prédictions")
st.dataframe(
    df[["datetime", "risk_score", "alert"]].tail(20),
    use_container_width=True
)
