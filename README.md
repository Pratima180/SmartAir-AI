# Intelligent Air Quality Monitoring and Pollution Prediction Using IoT and ML

An air quality system with simulated IoT nodes, next-day AQI prediction, a live dashboard and two-way device control.

## Dashboard

<img width="1535" height="770" alt="image" src="https://github.com/user-attachments/assets/7fc180c2-5b58-4577-a0b8-7954cfe4e4f2" />
<img width="1532" height="787" alt="image" src="https://github.com/user-attachments/assets/626aefe2-71ad-42c1-b5c5-c5896986ee37" />
<img width="1535" height="781" alt="image" src="https://github.com/user-attachments/assets/5025badc-1ba5-4323-a989-2bc7c9888e9e" />
<img width="1533" height="766" alt="image" src="https://github.com/user-attachments/assets/9ffa4c46-a069-4188-8170-745e2d605d3b" />
<img width="1535" height="772" alt="image" src="https://github.com/user-attachments/assets/1dfd22ff-102e-434e-9f40-85da88a8808d" />

## Architecture
Virtual sensor node -> MQTT broker -> Flask backend -> ML model -> Dashboard and alerts

## Features
- 12 simulated city nodes publishing data over MQTT
- Online/offline status using MQTT Last Will
- AUTO/ON/OFF control of a simulated air purifier from the dashboard
- Edge logic: purifier turns ON above AQI 200 and OFF below 180
- Next-day AQI prediction with alerts and health advice
- Readings stored in SQLite

MQTT topics: `smartairai/pratima_2026/<node>/{data,status,state,cmd}`

## Data
- **Training:** CPCB `city_day.csv` (Kaggle, 2015-2020, 26 Indian cities)
- **Live:** Open-Meteo Air Quality API (model-based values, not a physical sensor)
- **Replay:** dataset replay, also used as fallback for a single node

## Run (Windows PowerShell)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train.py
python app.py
```
In a second terminal:
```
venv\Scripts\activate
python publisher.py --all
```
Open http://127.0.0.1:5001

## Results (time-based test split)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (tomorrow = today) | 22.52 | 39.45 | 0.758 |
| Linear Regression | 22.17 | 36.40 | 0.794 |
| Random Forest | 22.68 | 37.11 | 0.786 |
| XGBoost (selected on validation data) | 21.49 | 37.00 | 0.788 |

Results may vary slightly with library versions.

## Limitations
- Sensors and purifier are simulated.
- The public MQTT broker has no authentication. Real devices need a private broker with a password and TLS.
- The model improves on the baseline mainly in RMSE, only slightly in MAE.

## Future Scope
Add real hardware (ESP32, PMS5003, MQ-135).

Attribution: Open-Meteo.com (CAMS / Copernicus), CPCB dataset via Kaggle.
