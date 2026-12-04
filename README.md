# 🏠 House Price Prediction For Istanbul

An end-to-end machine learning project that predicts the **monthly rent** of apartments in Istanbul, using listings collected from Hepsiemlak. It covers data collection, data cleaning, statistical analysis (outlier removal) and regression modeling.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Contents

- [About the Project](#-about-the-project)
- [Project Workflow](#-project-workflow)
- [Dataset](#-dataset)
- [Models and Results](#-models-and-results)
- [Example Prediction](#-example-prediction)
- [License](#-license)

---

## 📖 About the Project

The goal is to estimate an apartment's rent from its size, number of rooms, building age, floor and location (district / neighbourhood).

The data comes from **rental apartment listings in Istanbul** on [Hepsiemlak](https://www.hepsiemlak.com). The raw data contains numeric information embedded in text (`"39 m²"`, `"3+1"`, `"39 Yaşında"`, etc.), Turkish characters and inconsistent floor labels, so a large part of the project is dedicated to data cleaning.

## 🔄 Project Workflow

```
Raw data (hepsiemlak/*.csv)
        │
        ▼
 data_cleaning.ipynb  ──►  cleaned_data.csv
        │
        ▼
 statistical_analysis.ipynb  ──►  analysed_data.csv   (outlier removal with IQR)
        │
        ├──►  linear_regression.ipynb
        └──►  xgboost_regressor.ipynb
```

### 1️⃣ Data Cleaning (`data_cleaning.ipynb`)

- Multiple raw CSV files are merged into a single `DataFrame`.
- Columns that are not useful for modeling (image links, listing title, agency info, date, etc.) are dropped.
- Text fields are converted to numeric values:
  - **Rooms:** `"3+1"` → `room = 3`, `living_room = 1` (`Stüdyo` → `1+0`)
  - **Area:** `"39 m²"` → `area = 39`
  - **Building age:** `"39 Yaşında"` → `age = 39`, `"Sıfır Bina"` (brand-new) → `0`
  - **Floor:** labels such as `"Bahçe Katı"`, `"Zemin"`, `"Kot 1"`, `"Çatı Katı"` are mapped to numeric floors (basement floors get negative values)
  - **Price:** `"27.000"` → `27000`
- Location (`İstanbul / Şişli / Merkez Mah.`) is split into `city`, `district` and `neighbourhood`.
- Turkish characters are converted to English equivalents and text is lowercased (`Şişli` → `sisli`); `"Mah."` suffixes are removed.
- Listings priced **below 2,500 TL** are treated as invalid and removed.
- Output: `cleaned_data.csv`

### 2️⃣ Statistical Analysis (`statistical_analysis.ipynb`)

- Histograms and box plots are drawn for the numeric columns.
- Outliers are detected with the **IQR (Interquartile Range)** method:
  `lower bound = Q1 − 1.5·IQR`, `upper bound = Q3 + 1.5·IQR`
- Rows outside these bounds are removed.
- Output: `analysed_data.csv`

### 3️⃣ Modeling

Two regression models are compared using the same preprocessing `Pipeline` and the same train/test split:

| Step | Details |
|------|---------|
| Numeric features | `area`, `room`, `living_room`, `age`, `floor` → `StandardScaler` |
| Categorical features | `city`, `district`, `neighbourhood` → `OneHotEncoder(handle_unknown='ignore')` |
| Target | `price` (monthly rent, TL) |
| Train / Test | 75% / 25%, `random_state=31` |
| Metrics | MSE, RMSE, R² |

## 📊 Dataset

| File | Description |
|------|-------------|
| `hepsiemlak__1_.csv` | **Sample** of the raw scraped data (~70 listings) |
| `cleaned_data.csv` | Cleaned data (~7,700 listings) |
| `analysed_data.csv` | Data with outliers removed, used for modeling (~6,060 listings) |
| `analysed_data1.csv` | Alternative output of the analysis step (~6,940 listings) |

### Column Descriptions (cleaned data)

| Column | Type | Description |
|--------|------|-------------|
| `area` | int | Gross area (m²) |
| `room` | int | Number of rooms |
| `living_room` | int | Number of living rooms |
| `age` | int | Building age (0 = brand-new) |
| `floor` | int | Floor number (negative = basement) |
| `city` | str | City (currently only `istanbul`) |
| `district` | str | District (39 districts) |
| `neighbourhood` | str | Neighbourhood |
| `price` | int | Monthly rent (TL) — **target variable** |

After the analysis step, values range from 15–210 m² for area, 2,500–110,000 TL for price (median ≈ 35,000 TL) and 0–57 years for building age.

> ⚠️ Prices reflect the period in which the data was collected (February–March 2026). Rents change quickly, so predictions become outdated over time.

## 📈 Models and Results

Results on the test set (25%):

| Model | RMSE (TL) | R² |
|-------|-----------|-----|
| **Linear Regression** | ≈ 11,217 | **0.700** |
| XGBoost Regressor (`n_estimators=100`, `learning_rate=0.1`, `max_depth=5`) | ≈ 11,909 | 0.662 |

With the baseline configuration and no hyperparameter tuning, **linear regression** performed slightly better than XGBoost. One possible reason is that the dataset is relatively small and the high-cardinality one-hot encoded features (around 500 neighbourhoods) create a sparse space for tree-based models.

## 🔮 Example Prediction

The trained pipeline can predict the rent for a new apartment directly:

```python
import pandas as pd

example = pd.DataFrame({
    'area': [55],
    'room': [1],
    'living_room': [1],
    'age': [10],
    'floor': [2],
    'district': ['kadikoy'],
    'neighbourhood': ['moda'],
    'city': ['istanbul']
})

print(model.predict(example))
```

> Location values must be **lowercase and without Turkish characters** (`kadikoy`, `sisli`, `besiktas`), as in the cleaning step.

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## 👤 Author

**Barış Demirhan**

---

> ⚠️ This project is for educational and research purposes. The data was collected from publicly available listing pages; please respect the website's terms of use when working with it.
