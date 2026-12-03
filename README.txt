# AIRWATCH AI — CBSE Class XII Capstone Dashboard

A Streamlit prototype for the project **Air Quality Monitoring and Forecasting for SDG 3 – Good Health and Well-being**.

## Run on Windows 11

1. Install Python 3.10 or later from https://www.python.org/downloads/
2. Extract this ZIP file.
3. Open the extracted folder.
4. Click the folder address bar, type `cmd`, and press Enter.
5. Run:

```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

6. Streamlit will open the dashboard in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Included sections

- Overview with AQI estimate, PM2.5, PM10 and forecast peak
- 48-hour forecast chart and downloadable forecast CSV
- Historical trend analysis
- Advisory Centre with downloadable draft advisory
- Data & Model explanation and holdout evaluation
- About Project page with SDG 3 alignment and team roles
- CSV upload support

## CSV format for your own data

The uploaded CSV must contain at least 30 valid hourly records and these columns:

- `timestamp` (date/time)
- `pm25`
- `pm10`
- `temperature`
- `humidity`
- `wind_speed`

Optional: `aqi`. If omitted, the prototype creates an illustrative AQI proxy from PM2.5. This is **not** an official CPCB AQI calculation.

## Important academic and safety notes

- The built-in dataset is synthetic demonstration data, not live pollution readings.
- The built-in AQI value is an illustrative proxy, not an official CPCB AQI calculation.
- The current working forecasting baseline is a Random Forest model. Your project document describes LSTM/RNN as a planned model; do not claim an LSTM has been implemented unless your team trains and validates one.
- Forecasts and advisories are educational demonstrations, not medical advice or official warnings. Verify data with official monitoring sources and have an authorised person review public messages.
- The example AQI alert threshold of 200 is taken from the project plan as an example rule. It is not a universal medical threshold.
- Replace sample/demo values with verified data before presenting results as real.
