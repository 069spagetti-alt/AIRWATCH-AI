import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datetime import datetime, timedelta

st.set_page_config(page_title="AIRWATCH AI | Air Quality Intelligence", page_icon="🌿", layout="wide")

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#071522 0%,#0b1d2b 55%,#102b35 100%); color:#edf6f5;}
.block-container {padding-top:1.4rem; padding-bottom:2.5rem; max-width:1450px;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif; color:#f2fbfa;}
[data-testid="stSidebar"] {background:#0b1b28; border-right:1px solid #1b3a46;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#102b39,#0e2532); padding:17px 18px; border:1px solid #244552; border-radius:16px;}
[data-testid="stMetricLabel"] {color:#9fb9bd;}
[data-testid="stMetricValue"] {color:#f5fbfa;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-color:#23434d!important;}
.stButton>button {background:#24b8a2;color:#041b20;border:0;border-radius:10px;font-weight:700;}
.stButton>button:hover {background:#42d2ba;color:#041b20;}
div[data-testid="stAlert"] {border-radius:14px;}
.small-muted {color:#9bb5ba;font-size:0.88rem;}
.hero {background:linear-gradient(110deg,rgba(28,181,160,.16),rgba(38,111,137,.12)); border:1px solid #24515a; border-radius:20px; padding:22px 26px; margin-bottom:18px;}
.pill {display:inline-block;border:1px solid #367b78;color:#72e1cd;padding:4px 10px;border-radius:999px;font-size:12px;letter-spacing:.06em;}
</style>
""", unsafe_allow_html=True)

# ---------- Data + model helpers ----------
REQUIRED = ["timestamp", "pm25", "pm10", "temperature", "humidity", "wind_speed"]

def make_demo_data(hours=24*75, seed=12):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now().floor("h")
    ts = pd.date_range(end=end, periods=hours, freq="h")
    t = np.arange(hours)
    daily = 16*np.sin(2*np.pi*(t % 24)/24 - 1.1)
    weekly = 9*np.sin(2*np.pi*t/(24*7))
    seasonal = 0.035*t
    weather = 5*np.sin(2*np.pi*t/(24*11))
    pm25 = np.clip(54 + daily + weekly + seasonal + weather + rng.normal(0,7,hours), 8, 190)
    pm10 = np.clip(pm25*1.55 + rng.normal(8,12,hours), 15, 300)
    temp = 27 + 4*np.sin(2*np.pi*(t%24)/24 - 1.5) + rng.normal(0,1.2,hours)
    humidity = np.clip(58 - 10*np.sin(2*np.pi*(t%24)/24) + rng.normal(0,5,hours), 25, 90)
    wind = np.clip(7 + 2*np.sin(2*np.pi*t/(24*4)) + rng.normal(0,1.5,hours), 0.5, 18)
    # This is a project-demo proxy, not an official CPCB AQI calculation.
    aqi = np.clip(pm25*1.75 + rng.normal(0,8,hours), 10, 350)
    return pd.DataFrame({"timestamp":ts, "pm25":pm25, "pm10":pm10, "temperature":temp,
                         "humidity":humidity, "wind_speed":wind, "aqi":aqi})

def clean_uploaded(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    aliases = {"date":"timestamp","datetime":"timestamp","time":"timestamp","pm2.5":"pm25",
               "pm_2_5":"pm25","pm_25":"pm25","pm_10":"pm10","windspeed":"wind_speed"}
    df = df.rename(columns={c:aliases.get(c,c) for c in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for c in REQUIRED[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=REQUIRED).sort_values("timestamp")
    if "aqi" in df.columns:
        df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
    else:
        df["aqi"] = np.clip(df["pm25"]*1.75, 0, 500)
    if len(df) < 30:
        raise ValueError("Please upload at least 30 valid hourly rows for a meaningful demo forecast.")
    return df.reset_index(drop=True)

def add_features(df):
    x = df.copy()
    ts = pd.to_datetime(x["timestamp"])
    x["hour"] = ts.dt.hour
    x["dayofweek"] = ts.dt.dayofweek
    x["month"] = ts.dt.month
    x["pm25_lag1"] = x["pm25"].shift(1)
    x["pm25_lag3"] = x["pm25"].shift(3)
    x["pm10_lag1"] = x["pm10"].shift(1)
    x["aqi_lag1"] = x["aqi"].shift(1)
    return x.dropna().reset_index(drop=True)

def train_and_forecast(df, horizon=48):
    featured = add_features(df)
    feature_cols = ["hour","dayofweek","month","temperature","humidity","wind_speed",
                    "pm25_lag1","pm25_lag3","pm10_lag1","aqi_lag1"]
    if len(featured) < 25:
        raise ValueError("Not enough clean data after feature preparation.")
    split = max(int(len(featured)*0.8), 1)
    train, test = featured.iloc[:split], featured.iloc[split:]
    model = RandomForestRegressor(n_estimators=180, max_depth=10, min_samples_leaf=2,
                                  random_state=42, n_jobs=-1)
    model.fit(train[feature_cols], train["aqi"])
    metrics = None
    if len(test):
        pred_test = model.predict(test[feature_cols])
        metrics = {"mae":mean_absolute_error(test["aqi"],pred_test),
                   "rmse":np.sqrt(mean_squared_error(test["aqi"],pred_test))}
    history = df.copy().sort_values("timestamp").reset_index(drop=True)
    future_rows = []
    for _ in range(horizon):
        last = history.iloc[-1]
        next_ts = pd.Timestamp(last["timestamp"]) + pd.Timedelta(hours=1)
        row = {
            "timestamp":next_ts,
            "temperature":float(last["temperature"] + np.random.normal(0,0.25)),
            "humidity":float(np.clip(last["humidity"] + np.random.normal(0,0.8),15,100)),
            "wind_speed":float(max(0.2,last["wind_speed"] + np.random.normal(0,0.35))),
            "pm25":float(last["pm25"]),
            "pm10":float(last["pm10"]),
            "aqi":float(last["aqi"])
        }
        feats = pd.DataFrame([{
            "hour":next_ts.hour,"dayofweek":next_ts.dayofweek,"month":next_ts.month,
            "temperature":row["temperature"],"humidity":row["humidity"],"wind_speed":row["wind_speed"],
            "pm25_lag1":history.iloc[-1]["pm25"],
            "pm25_lag3":history.iloc[-3]["pm25"] if len(history)>=3 else history.iloc[-1]["pm25"],
            "pm10_lag1":history.iloc[-1]["pm10"],"aqi_lag1":history.iloc[-1]["aqi"]
        }])
        forecast_aqi = float(np.clip(model.predict(feats[feature_cols])[0],0,500))
        # Keep the recursive demo series coherent; pollutant estimates are indicative.
        row["aqi"] = forecast_aqi
        row["pm25"] = float(np.clip(forecast_aqi/1.75,0,300))
        row["pm10"] = float(np.clip(row["pm25"]*1.55,0,500))
        future_rows.append(row)
        history = pd.concat([history,pd.DataFrame([row])],ignore_index=True)
    return model, pd.DataFrame(future_rows), metrics

def risk_label(value):
    if value <= 50: return "Good", "success"
    if value <= 100: return "Satisfactory", "success"
    if value <= 200: return "Moderate", "warning"
    if value <= 300: return "Poor", "error"
    if value <= 400: return "Very Poor", "error"
    return "Severe", "error"

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🌿 AIRWATCH AI")
    st.caption("Air Quality Intelligence")
    st.markdown("---")
    page = st.radio("NAVIGATION", ["Overview","Forecast & Trends","Advisory Centre","Data & Model","About Project"], label_visibility="visible")
    st.markdown("---")
    st.markdown("### DATA SOURCE")
    source_mode = st.radio("Choose data", ["Built-in demo dataset","Upload my CSV"], label_visibility="collapsed")
    uploaded = None
    if source_mode == "Upload my CSV":
        uploaded = st.file_uploader("Upload hourly air-quality CSV", type=["csv"])
    st.markdown("---")
    st.caption("CBSE Class XII · Artificial Intelligence (843)")
    st.caption("SDG 3 · Good Health and Well-being")

# ---------- Load data ----------
is_demo = source_mode == "Built-in demo dataset" or uploaded is None
try:
    if source_mode == "Upload my CSV" and uploaded is not None:
        data = clean_uploaded(pd.read_csv(uploaded))
        is_demo = False
    else:
        data = make_demo_data()
        is_demo = True
except Exception as e:
    st.error(f"Could not read the uploaded file: {e}")
    st.info("Using the built-in demonstration dataset for now.")
    data = make_demo_data()
    is_demo = True

try:
    model, forecast, metrics = train_and_forecast(data, 48)
except Exception as e:
    st.error(f"Forecast could not be generated: {e}")
    st.stop()

current = data.iloc[-1]
peak = forecast.loc[forecast["aqi"].idxmax()]
peak_label, _ = risk_label(peak["aqi"])
latest_label, latest_color = risk_label(current["aqi"])
max_forecast = float(forecast["aqi"].max())
max_label, _ = risk_label(max_forecast)

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="pill">AIR QUALITY · FORECASTING · PUBLIC HEALTH</div>
  <h1 style="margin:12px 0 4px 0;font-size:2.25rem;">Breathe smarter. Prepare earlier.</h1>
  <div class="small-muted">An AI-assisted monitoring and advisory dashboard for proactive air-quality awareness.</div>
</div>
""", unsafe_allow_html=True)
if is_demo:
    st.warning("DEMO MODE: All readings are simulated for interface demonstration. They are not live measurements and must not be used for health or emergency decisions.")
else:
    st.success(f"Uploaded dataset loaded · {len(data):,} valid records · {data['timestamp'].min():%d %b %Y} to {data['timestamp'].max():%d %b %Y}")

# ---------- Pages ----------
if page == "Overview":
    st.subheader("Environmental snapshot")
    st.caption(f"Latest record: {pd.Timestamp(current['timestamp']).strftime('%d %b %Y · %I:%M %p')}  |  Status: {latest_label}")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("AQI estimate", f"{current['aqi']:.0f}", latest_label)
    c2.metric("PM2.5", f"{current['pm25']:.1f} µg/m³")
    c3.metric("PM10", f"{current['pm10']:.1f} µg/m³")
    c4.metric("48h forecast peak", f"{max_forecast:.0f}", max_label)
    st.markdown("### Air quality at a glance")
    left,right = st.columns([1.45,1])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data.tail(168)["timestamp"],y=data.tail(168)["aqi"],mode="lines",name="Recent AQI",line=dict(color="#43d6bd",width=2.5),fill="tozeroy",fillcolor="rgba(67,214,189,.10)"))
        fig.add_trace(go.Scatter(x=forecast["timestamp"],y=forecast["aqi"],mode="lines",name="48h forecast",line=dict(color="#f3b85b",width=2.5,dash="dash")))
        fig.add_hline(y=200,line_dash="dot",line_color="#ed6b6b",annotation_text="Project alert threshold (200)")
        fig.update_layout(height=350,template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=10,r=10,t=20,b=10),legend=dict(orientation="h",y=1.12),yaxis_title="AQI estimate",xaxis_title="")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("#### Forecast risk")
        st.metric("Highest predicted AQI",f"{max_forecast:.0f}",max_label)
        st.metric("Expected peak window",pd.Timestamp(peak["timestamp"]).strftime("%d %b · %I %p"))
        if max_forecast > 200:
            st.error("Elevated-risk forecast: review the predicted period and prepare a public advisory.")
        else:
            st.success("No forecast value crosses the example project alert threshold.")
        st.caption("The 200 threshold is the example rule described in the project document, not a universal medical threshold.")
    st.markdown("### Weather context")
    w1,w2,w3 = st.columns(3)
    w1.metric("Temperature",f"{current['temperature']:.1f} °C")
    w2.metric("Humidity",f"{current['humidity']:.0f}%")
    w3.metric("Wind speed",f"{current['wind_speed']:.1f} km/h")
    st.markdown("### How the system works")
    st.markdown("**Data intake → Forecast → Risk classification → Advisory review.** The model estimates upcoming AQI from historical pollution and weather patterns. The advisory remains a draft for a human official to review.")

elif page == "Forecast & Trends":
    st.subheader("Forecast & historical analysis")
    st.caption("Forecasts are generated by a Random Forest demonstration model using the selected dataset. This is a working baseline, not the LSTM described as a planned option in the project document.")
    tab1,tab2 = st.tabs(["48-hour forecast","Historical patterns"])
    with tab1:
        fig = px.line(forecast,x="timestamp",y="aqi",markers=True,title="Predicted AQI · next 48 hours")
        fig.add_hline(y=200,line_dash="dash",line_color="#e66d6d",annotation_text="Example alert threshold")
        fig.update_traces(line_color="#42d3bd")
        fig.update_layout(template="plotly_dark",height=400,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",yaxis_title="AQI estimate",xaxis_title="")
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(forecast[["timestamp","aqi","pm25","pm10","temperature","humidity","wind_speed"]].round(1),use_container_width=True,hide_index=True)
        st.download_button("⬇ Download forecast CSV",forecast.to_csv(index=False).encode("utf-8"),"airwatch_48_hour_forecast.csv","text/csv")
    with tab2:
        metric = st.selectbox("Select variable",["aqi","pm25","pm10","temperature","humidity","wind_speed"])
        hist = px.line(data.tail(24*14),x="timestamp",y=metric,title=f"Recent {metric.upper()} trend")
        hist.update_traces(line_color="#42d3bd")
        hist.update_layout(template="plotly_dark",height=370,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",xaxis_title="",yaxis_title=metric.upper())
        st.plotly_chart(hist,use_container_width=True)
        hourly = data.assign(hour=pd.to_datetime(data["timestamp"]).dt.hour).groupby("hour")[metric].mean().reset_index()
        bar = px.bar(hourly,x="hour",y=metric,title=f"Average {metric.upper()} by hour of day")
        bar.update_traces(marker_color="#42d3bd")
        bar.update_layout(template="plotly_dark",height=300,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",xaxis_title="Hour of day")
        st.plotly_chart(bar,use_container_width=True)
    if metrics:
        st.markdown("#### Baseline model holdout evaluation")
        a,b = st.columns(2)
        a.metric("Mean Absolute Error",f"{metrics['mae']:.2f}")
        b.metric("Root Mean Squared Error",f"{metrics['rmse']:.2f}")
        st.caption("Metrics are calculated on the final 20% time-ordered holdout portion of the selected dataset.")

elif page == "Advisory Centre":
    st.subheader("Public advisory centre")
    st.caption("Draft communication for review by an authorised public-health or school official.")
    if max_forecast > 200:
        st.error(f"Forecast risk flag: maximum predicted AQI is {max_forecast:.0f}. Expected peak: {pd.Timestamp(peak['timestamp']).strftime('%d %b %Y, %I %p')}.")
    else:
        st.success(f"No predicted AQI value exceeds the example project threshold of 200. Maximum forecast: {max_forecast:.0f}.")
    location = st.text_input("Area / location label", "Monitoring area")
    language = st.selectbox("Advisory language",["English"])
    severity = "HIGH-RISK AIR QUALITY ALERT" if max_forecast > 200 else "AIR QUALITY MONITORING UPDATE"
    advice = (f"{severity}\\nArea: {location}\\nExpected peak window: {pd.Timestamp(peak['timestamp']).strftime('%d %b %Y, %I %p')}\\n"
              f"Highest forecast AQI estimate: {max_forecast:.0f}\\n"
              "This is an AI-generated draft based on the available dataset. Please verify with official monitoring sources before public release. "
              "Sensitive individuals should follow official local health guidance and limit strenuous outdoor activity during poor air-quality periods.")
    st.text_area("Generated advisory draft",advice,height=190)
    st.download_button("⬇ Download advisory (.txt)",advice.encode("utf-8"),"airwatch_advisory.txt","text/plain")
    st.info("This dashboard does not send SMS, social posts, emergency alerts, or medical advice. A responsible official must verify and approve any message.")

elif page == "Data & Model":
    st.subheader("Data laboratory")
    st.markdown("#### Dataset preview")
    st.dataframe(data.tail(25).round(2),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download loaded dataset",data.to_csv(index=False).encode("utf-8"),"airwatch_dataset.csv","text/csv")
    st.markdown("#### Model information")
    m1,m2,m3 = st.columns(3)
    m1.metric("Algorithm","Random Forest")
    m2.metric("Forecast horizon","48 hours")
    m3.metric("Input records",f"{len(data):,}")
    st.markdown("""
    **Inputs used**
    - Historical PM2.5, PM10 and AQI estimates
    - Temperature, humidity and wind speed
    - Time features: hour, day of week and month
    - Lag features: previous pollutant and AQI values

    **Important implementation note:** The submitted project plan mentions an LSTM/RNN time-series model. This dashboard currently includes a functioning Random Forest baseline so the prototype can run without claiming that an LSTM has already been trained. The model can be replaced after the team has prepared and validated its actual dataset and LSTM.
    """)
    if metrics:
        st.markdown("#### Evaluation")
        st.write(f"MAE: **{metrics['mae']:.2f}** · RMSE: **{metrics['rmse']:.2f}**")
    st.warning("The built-in dataset is synthetic. For a real project evaluation, upload verified data with the required columns. The demo AQI proxy is not an official CPCB AQI computation.")

elif page == "About Project":
    st.subheader("About AIRWATCH AI")
    st.markdown("""
    **Project:** Air Quality Monitoring and Forecasting for SDG 3 – Good Health and Well-being  
    **Institution:** Excellencia Infinitum School  
    **Class:** XII · **Subject:** Artificial Intelligence (843)  
    **Academic year:** 2026–27

    ### The problem
    Poor air quality, including elevated PM2.5 and PM10, can affect respiratory health. Public communication is often reactive, so the project explores how forecasting and clear advisories could help people prepare earlier.

    ### Intended users
    - Primary: local public-health officials and government agencies
    - Secondary: high-risk citizens, including children, older adults and people with respiratory conditions

    ### Project workflow
    1. Collect historical pollution and meteorological data.
    2. Prepare and analyse the data.
    3. Forecast air-quality indicators for the next 24–48 hours.
    4. Apply an example risk-classification rule.
    5. Draft an advisory for human review.

    ### SDG alignment
    **SDG 3 – Good Health and Well-being:** the project explores how data and AI can support awareness and preventative public-health communication.
    """)
    st.markdown("### Team")
    team = pd.DataFrame([
        ["Sumed Sharma","Project Leader / Communications"],
        ["Sayyad Maaz","Data Expert"],
        ["Ayan Khan","Information Researcher"],
        ["Ruthik","Designer / Video Producer"],
        ["Sashank Reddy","Prototype Builder / Coder"],
        ["Prajwal Vanchangiri","Tester"]
    ],columns=["Member","Role"])
    st.dataframe(team,use_container_width=True,hide_index=True)
    st.caption("Please confirm team names, roles and the approved team size with your teacher before final submission.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#88a6ac;font-size:12px;'>AIRWATCH AI · CBSE Class XII Artificial Intelligence (843) · Educational prototype · Verify readings with official sources</div>",unsafe_allow_html=True)
