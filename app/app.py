import streamlit as st
import pandas as pd
import joblib
import shap
import plotly.graph_objects as go

st.set_page_config(page_title="Churn Radar", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Gabarito:wght@400;500;700&display=swap');

.stApp, h1, h2, h3, h4, p, label, li, span[data-testid="stMetricValue"] {
    font-family: 'Gabarito', sans-serif;
}
</style>
""", unsafe_allow_html=True)

model = joblib.load("models/xgb_churn.joblib")
columns = joblib.load("models/columns.joblib")
CUTOFF = 0.3

# ---------- sidebar: inputs ----------
st.sidebar.header("Customer profile")

st.sidebar.subheader("Account")
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
payment = st.sidebar.selectbox("Payment method", [
    "Bank transfer (automatic)", "Credit card (automatic)",
    "Electronic check", "Mailed check"])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly = st.sidebar.number_input("Monthly charges ($)", 18.0, 120.0, 70.0)
paperless = st.sidebar.toggle("Paperless billing")
senior = st.sidebar.toggle("Senior citizen")

st.sidebar.subheader("Services")
internet = st.sidebar.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
security = st.sidebar.toggle("Online security")
support = st.sidebar.toggle("Tech support")

# ---------- build the model input ----------
row = pd.DataFrame(0, index=[0], columns=columns)
row["tenure"] = tenure
row["MonthlyCharges"] = monthly
row["TotalCharges"] = tenure * monthly
row["SeniorCitizen"] = int(senior)

def tick(col):
    if col in columns:
        row[col] = 1

if contract != "Month-to-month":
    tick(f"Contract_{contract}")
if internet != "DSL":
    tick(f"InternetService_{internet}")
if payment != "Bank transfer (automatic)":
    tick(f"PaymentMethod_{payment}")
if paperless:
    tick("PaperlessBilling_Yes")
if security:
    tick("OnlineSecurity_Yes")
if support:
    tick("TechSupport_Yes")

prob = model.predict_proba(row)[0, 1]

if prob < CUTOFF:
    level, color = "Low", "#22C55E"
elif prob < 0.6:
    level, color = "Medium", "#F59E0B"
else:
    level, color = "High", "#EF4444"

# ---------- main page ----------
st.title("Churn Radar")
st.caption("Predict which telecom customers are about to leave, and why.")

left, right = st.columns([1.2, 1])

with left:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 30], "color": "#10261A"},
                {"range": [30, 60], "color": "#2A2410"},
                {"range": [60, 100], "color": "#2B1313"},
            ],
            "threshold": {"line": {"color": "white", "width": 3}, "value": CUTOFF * 100},
        },
    ))
    fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
                      font={"color": "#E6EDF7", "family": "Gabarito"},
                      margin=dict(t=30, b=0, l=30, r=30))
    st.plotly_chart(fig, use_container_width=True)

with right:
    c1, c2 = st.columns(2)
    c1.metric("Risk level", level)
    c2.metric("Tenure", f"{tenure} mo")
    c3, c4 = st.columns(2)
    c3.metric("Monthly bill", f"${monthly:.0f}")
    c4.metric("Contract", contract)

    if prob >= CUTOFF:
        st.error("Worth a retention offer. Try a longer-contract discount.")
    else:
        st.success("Looks stable. No action needed.")

st.subheader("Why this score?")

explainer = shap.TreeExplainer(model)
sv = explainer(row)
contrib = pd.Series(sv.values[0], index=columns)
top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:6]
top = top.iloc[::-1]  # flip so the biggest sits at the top of the chart

bar = go.Figure(go.Bar(
    x=top.values,
    y=[name.replace("_", ": ") for name in top.index],
    orientation="h",
    marker_color=["#EF4444" if v > 0 else "#22C55E" for v in top.values],
))
bar.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
                  plot_bgcolor="rgba(0,0,0,0)",
                  font={"color": "#E6EDF7", "family": "Gabarito"},
                  margin=dict(t=10, b=30, l=10, r=10),
                  xaxis_title="Push toward churn →   |   ← push toward staying")
st.plotly_chart(bar, use_container_width=True)
