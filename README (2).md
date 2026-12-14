# ✈️ Flight Price Prediction

A machine learning project that predicts **domestic flight ticket prices in India** from the airline, route, number of stops, journey date and flight times. The project includes a full data analysis report and compares Decision Tree and Random Forest models. A tuned **Random Forest** performed best, with an **R² of 0.84**.

---

## 📌 Problem Statement

Flight ticket prices are hard to predict: the price of the same flight can change from one day to the next. This project uses machine learning to estimate fares, so that:

- **travellers** can plan cost-effective journeys
- **airlines** can understand what prices they can maintain
- **travel platforms** can improve fare recommendations

**Task 1:** Prepare a complete data analysis report on the given data.
**Task 2:** Build a predictive model that helps customers predict future flight prices and plan their journeys.

---

## 📂 Dataset

- **File:** `Flight_Fare.csv`
- **Size:** 10,683 rows × 11 columns (10,368 after cleaning)
- **Period:** journeys from March to June 2019
- **Target:** `Price` (₹1,759 to ₹79,512)

| Column | Description |
|---|---|
| `Airline` | Airline name (12 airlines) |
| `Date_of_Journey` | Date of travel |
| `Source` / `Destination` | Departure and arrival cities |
| `Route` | Airports on the way |
| `Dep_Time` / `Arrival_Time` | Departure and arrival times |
| `Duration` | Total flight time |
| `Total_Stops` | Number of stops (0 to 4) |
| `Additional_Info` | Extra details, such as meal or baggage not included |

---

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** pandas, NumPy, Matplotlib, Seaborn, scikit-learn, pickle
- **Environment:** Jupyter Notebook

---

## 🔄 Project Workflow

1. **Basic checks:** shape, data types, summary statistics and unique values
2. **Data cleaning:** removed 1 row with missing values and 220 duplicate rows
3. **Exploratory data analysis:** price distribution, airline share, and price by airline, source and destination
4. **Feature engineering:** extracted day and month from `Date_of_Journey`, and hours and minutes from `Dep_Time`, `Arrival_Time` and `Duration`
5. **Encoding:** mapped `Airline`, `Source`, `Destination` and `Total_Stops` to numbers
6. **Feature selection:** dropped `Route` (it overlaps with `Total_Stops`) and `Additional_Info` (about 80% "No info")
7. **Outlier removal:** removed extreme prices (above ₹23,026) using the IQR method
8. **Model building:** 80/20 train-test split, trained Decision Tree and Random Forest models
9. **Hyperparameter tuning:** GridSearchCV with 5-fold cross-validation
10. **Model saving:** saved the best model as `flight_rf.pkl` and used it to predict sample fares

---

## 📊 Key EDA Insights

- **Prices:** most tickets cost ₹3,000 to ₹6,000 (about 28%), followed by ₹6,000 to ₹9,000 (about 24%).
- **Airlines:** Jet Airways has the most flights (about 35%), followed by IndiGo (about 20%) and Air India.
- **Most expensive airline:** Jet Airways Business has the highest fares. SpiceJet and Trujet have the lowest.
- **Source:** flights from Delhi have the highest average price, and flights from Chennai the lowest.
- **Destination:** about 40% of flights go to Cochin, and 25 to 30% go to Bangalore. New Delhi and Cochin have the highest fares.
- **Correlation:** price is moderately correlated with the number of stops and with flight duration.

---

## 🤖 Model Performance

Test set: 20% of the data

| Model | R² | MAE (₹) | RMSE (₹) |
|---|---|---|---|
| Decision Tree | 0.690 | 1,325.79 | 2,242.04 |
| Decision Tree (tuned) | 0.796 | 1,278.35 | 1,819.49 |
| Random Forest | 0.810 | 1,126.07 | 1,757.63 |
| **Random Forest (tuned)** | **0.840** | **1,070.72** | **1,611.79** |

**Best model:** tuned Random Forest (`n_estimators=200`, `max_depth=20`, `min_samples_split=10`). It explains about **84%** of the variation in ticket prices, and its predictions are off by about **₹1,071** on average.

---

## 🔮 Making Predictions

```python
import pickle
import pandas as pd

with open("flight_rf.pkl", "rb") as f:
    model = pickle.load(f)

flight = pd.DataFrame({
    "Airline": [0],        # Jet Airways
    "Source": [1],         # Kolkata
    "Destination": [2],    # Delhi
    "Total_Stops": [1],    # 1 stop
    "Journey_day": [14], "Journey_month": [1],
    "Dep_hour": [7], "Dep_min": [40],
    "Arrival_hour": [12], "Arrival_min": [30],
    "Duration_hour": [5], "Duration_min": [70]
})

print(model.predict(flight))   # ≈ ₹11,500
```

<details>
<summary><b>Encoding reference</b></summary>

| Feature | Encoding |
|---|---|
| Airline | Jet Airways 0, IndiGo 1, Air India 2, Multiple carriers 3, SpiceJet 4, Vistara 5, Air Asia 6, GoAir 7, Multiple carriers Premium economy 8, Jet Airways Business 9, Vistara Premium economy 10, Trujet 11 |
| Source | Delhi 0, Kolkata 1, Banglore 2, Mumbai 3, Chennai 4 |
| Destination | Cochin 0, Banglore 1, Delhi 2, New Delhi 3, Hyderabad 4, Kolkata 5 |
| Total_Stops | non-stop 0, 1 stop 1, 2 stops 2, 3 stops 3, 4 stops 4 |

</details>

---

## 📁 Repository Structure

```
├── Flight_Price_Prediction.ipynb   # EDA, feature engineering, model building
├── Flight_Fare.csv                 # Dataset
├── flight_rf.pkl                   # Saved Random Forest model (optional)
└── README.md
```

---

## ▶️ How to Run

```bash
git clone https://github.com/anandhu1628-del/flight-price-prediction.git
cd flight-price-prediction
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Flight_Price_Prediction.ipynb
```

---

## 🚀 Future Improvements

- Use one-hot encoding for `Airline`, `Source` and `Destination`, which have no natural order
- Try gradient boosting models such as XGBoost, LightGBM or CatBoost
- Add features like days before departure, weekend or holiday flags, and time of day
- Deploy the model as a web app with Streamlit or Flask

---

## 🙋 Author

**Anandhu**
- GitHub: [anandhu1628-del](https://github.com/anandhu1628-del)
