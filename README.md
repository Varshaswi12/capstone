# ⚡ Indian Energy Demand Prediction (Time-Series 60-Min Dataset)

## 🧩 Project Overview
This project predicts **hourly energy demand across different regions in India** using a time-series dataset of power consumption.  
The aim is to forecast **future energy requirements** for better planning, sustainability, and load balancing in the Indian power grid.

A **deep learning (LSTM)** model is used to analyze historical power demand and generate short-term forecasts based on hourly data.

---

## 📊 Dataset Information

**Dataset Used:**  
👉 [Indian Energy Demand Dataset (Kaggle)](https://www.kaggle.com/datasets/taranvee/indian-energy-demand-dataset)  

**About the Dataset:**
- **Source:** Kaggle  
- **Region:** India 🇮🇳  
- **Time Interval:** 60 minutes (hourly)  
- **Attributes:**
  - `DateTime` — Timestamp of measurement  
  - `Energy_Demand (MW)` — Total electricity demand  
  - `Temperature (°C)` — Ambient temperature  
  - `Humidity (%)` — Atmospheric humidity  
  - `Wind Speed (m/s)` — Wind factor affecting energy consumption  
  - `Region` — Regional division for data segmentation  

---

## 🧰 Tools and Technologies Used
- **Language:** Python 🐍  
- **Framework:** Flask (for backend)  
- **Libraries:**
  - `pandas`, `numpy` → Data cleaning and feature processing  
  - `matplotlib`, `seaborn` → Visualization and trend analysis  
  - `scikit-learn` → Feature scaling and evaluation metrics  
  - `tensorflow`, `keras` → LSTM model for time series prediction  
- **API:** Integrated **OpenWeatherMap API** for real-time temperature and weather data  
- **Deployment:** Flask (backend) + Netlify (frontend)  

---

## 🤖 Machine Learning Approach

1. **Data Preprocessing**
   - Parsed datetime columns and ensured hourly format (60 min)
   - Normalized data using MinMaxScaler
   - Split into train/test sets (80:20 ratio)

2. **Model Used:**  
   **LSTM (Long Short-Term Memory)**  
   - Input: Previous 24 hours’ data  
   - Output: Predicted next-hour energy demand  

3. **Evaluation Metrics**
   - **MAE (Mean Absolute Error)**  
   - **RMSE (Root Mean Square Error)**  
   - **R² Score**

---

## ⚙️ Project Workflow

1. Load and clean dataset (India Energy Demand)  
2. Resample data to hourly intervals if required  
3. Train LSTM model on sequential data  
4. Integrate Flask API for model predictions  
5. Visualize results on the web (Netlify deployment)

---

## 📈 Sample Output

| Date       | Hour | Predicted Energy (MW) |
|-------------|------|----------------------|
| 2025-11-04  | 10:00 | 28883.5 |
| 2025-11-04  | 11:00 | 29012.1 |
| 2025-11-04  | 12:00 | 29105.6 |

---

## 🌍 Results and Insights

✅ Accurate hourly predictions for Indian energy demand  
✅ Captured daily and seasonal variations  
✅ Useful for grid management, power allocation, and renewable energy optimization  

---

## 🚀 Future Scope

- Add weather-based forecasting integration  
- Build a regional dashboard showing state-wise forecasts  
- Use hybrid models combining **LightGBM + LSTM**  
- Include renewable energy production data (solar/wind)  


## 📎 References

- [Indian Energy Demand Dataset – Kaggle](https://www.kaggle.com/datasets/taranvee/indian-energy-demand-dataset)  
- [OpenWeatherMap API](https://openweathermap.org/api)

---

⭐ *If you liked this project, give it a ⭐ on GitHub!*  
