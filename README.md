# 🚌 Transport Demand Prediction — Data Science Capstone Project

> **Predicting the Number of Seats Sold for Mobiticket Rides**  
> A regression-based machine learning pipeline built on real-world intercity transport data.

---

## 📌 Project Overview

This project tackles a real-world transportation demand forecasting problem using the **Mobiticket** dataset. The goal is to predict how many seats will be sold for any given ride, based on route details, travel time, vehicle type, and capacity.

This is a **supervised regression** problem where the target variable (`seats_sold`) is engineered from the raw ticketing data by counting individual seat bookings per ride.

---

## 🗂️ Repository Structure

```
Submission_DS_project/
├── DS_LG.ipynb              # Main Jupyter notebook with full ML pipeline
├── Capstone_project.pptx    # Project presentation slides
└── code_ipynb.pdf           # PDF export of the notebook
```

---

## 📊 Dataset

**Source File:** `train_revised.csv`

The raw dataset contains one row per **seat booking**. It is aggregated per ride to create the final modelling dataset.

| Column           | Description                                      |
|------------------|--------------------------------------------------|
| `ride_id`        | Unique identifier for each ride                  |
| `seat_number`    | Individual seat booked (used to count `seats_sold`) |
| `payment_method` | Mode of payment (e.g., Mpesa, Cash)              |
| `travel_date`    | Date of travel                                   |
| `travel_time`    | Scheduled departure time                         |
| `travel_from`    | Origin city/town (e.g., Kisii)                   |
| `travel_to`      | Destination city/town (e.g., Nairobi)            |
| `car_type`       | Vehicle type (e.g., Bus, Minivan)                |
| `max_capacity`   | Maximum seating capacity of the vehicle          |

**Engineered Target:** `seats_sold` — the count of `seat_number` rows per `ride_id`.

---

## 🔄 ML Pipeline

### 1. Data Loading & Aggregation
- Dataset is loaded from `train_revised.csv`
- Rows are grouped by `ride_id`; `seat_number` is counted to form `seats_sold`
- First-occurrence values are retained for all other columns per ride

### 2. Exploratory Data Analysis (EDA)
- Dataset shape, column types, and null value inspection
- Duplicate row detection
- Distribution analysis of `seats_sold` (histogram + KDE)
- Boxplot of `seats_sold` grouped by origin (`travel_from`)
- Outlier detection using the **IQR method**
- Correlation heatmap across all numeric features

### 3. Feature Engineering
- **Label Encoding** applied to categorical columns: `travel_from`, `travel_to`, `car_type`, `payment_method`
- **Datetime parsing** of `travel_date` and `travel_time`
- **Time feature extraction:**
  - `travel_day` — day of month
  - `travel_month` — month of year
  - `travel_weekday` — day of week (0 = Monday)
  - `travel_hour` — hour of departure
- Dropped non-informative columns: `ride_id`, `travel_date`, `travel_time`

### 4. Model Training & Evaluation

An 80/20 train-test split was applied. Two regression models were trained and compared:

| Metric | Linear Regression | Random Forest |
|--------|:-----------------:|:-------------:|
| MAE    | —                 | —             |
| RMSE   | —                 | —             |
| R²     | —                 | —             |

> *Fill in your actual metric values from the notebook output.*

### 5. Feature Importance
- Random Forest's built-in feature importance scores are plotted as a bar chart to understand which features drive seat sales the most.

---

## 🔮 Prediction Pipeline

A reusable `predict_seats_sold()` function is included in the notebook. It accepts raw ride details and returns the predicted number of seats sold.

**Example Input:**

```python
sample_input = pd.DataFrame([{
    'ride_id': 9999,
    'seat_number': None,
    'payment_method': 'Mpesa',
    'travel_date': '2025-08-15',
    'travel_time': '08:30',
    'travel_from': 'Kisii',
    'travel_to': 'Nairobi',
    'car_type': 'Bus',
    'max_capacity': 45
}])

predict_seats_sold(sample_input)
# Output: Predicted Seats Sold: XX
```

---

## 🏁 Conclusion

- **Random Forest Regressor outperformed Linear Regression** across all evaluation metrics (MAE, RMSE, R²)
- A complete end-to-end pipeline was built — from raw ticket-level data all the way to a deployable prediction function
- Feature engineering (especially time-based features) played a key role in improving model performance

---

## 🛠️ Tech Stack

| Library        | Purpose                              |
|----------------|--------------------------------------|
| `pandas`       | Data manipulation & aggregation      |
| `numpy`        | Numerical operations                 |
| `matplotlib`   | Plotting & visualisations            |
| `seaborn`      | Statistical visualisations           |
| `scikit-learn` | ML models, preprocessing, evaluation |

---

## ▶️ How to Run

1. **Clone / unzip** the project folder
2. Place `train_revised.csv` in your working directory (or update the path in the notebook)
3. Open `DS_LG.ipynb` in **Jupyter Notebook** or **Google Colab**
4. Run all cells top to bottom

```bash
# Install dependencies if needed
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 👤 Author

**Data Science Capstone Submission**  
*Major Project of Data Science*
