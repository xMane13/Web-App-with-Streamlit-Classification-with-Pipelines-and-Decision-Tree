# Credit Card Default — Streamlit + Decision Tree Pipeline

Project for the course: interactive web app (EDA + classification) using **Streamlit** and a **scikit-learn Pipeline** with `ColumnTransformer` and **Decision Tree**.

## 📁 Repository Structure

```
.
├── app.py                         # Streamlit app (EDA + prediction with form)
├── cc_default_pipeline.pkl        # Trained pipeline (preprocessing + tree) ready to load in the app
├── default of credit card clients.xls   # UCI dataset (Taiwan Credit Default)
├── MachineAssigment.ipynb         # Notebook for training the pipeline
└── requirements.txt               # Exact dependencies
```

## 🚀 Requirements and Installation

1) Create and activate a virtual environment (optional but recommended):

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows (PowerShell)
```

2) Install dependencies:

```bash
pip install -r requirements.txt
```

> Includes `xlrd` (for `.xls`) and `openpyxl` (for `.xlsx`).  
> `scikit-learn==1.5.1` avoids incompatibility issues when loading the `.pkl`.

## ▶️ Run the App

```bash
streamlit run app.py
```

In the browser:
1. In the **sidebar**, upload the dataset (`default of credit card clients.xls` or an equivalent CSV).
2. Explore the **EDA** (charts, filters, and KPIs).
3. Go to **Prediction** and complete the **form** to generate a prediction using the loaded pipeline.

## 📊 What does the EDA include?

- **KPIs** (show values of the filtered subset):
  - **Default Rate** (% of clients in default).
  - **Avg LIMIT_BAL** (average credit limit).
  - **Avg AGE** (average client age).

- **Interactive visualizations**:
  - Class distribution (**default**).
  - **Boxplot** of `LIMIT_BAL` by `default`.
  - **Scatter** `AGE` vs `LIMIT_BAL` colored by `default`.
  - (extra) **Correlation heatmap** of numerical variables.

- **Filters**: `sex`, `education`, `marriage`, `default`.

## 🔮 Prediction

- The form receives a **new row** (main features of the dataset).  
- The app **maps human-readable labels** → internal codes (e.g., *Female/Male*, *University*…).  
- It passes through the **Pipeline** (`ColumnTransformer` + `DecisionTreeClassifier`) and returns:
  - **Predicted default**: `Yes (Default)` / `No (No Default)`.
  - **Probability of default** (if the model supports `predict_proba`).

> Note: if your model was trained including an `ID` column, the app injects it with 0 to avoid errors. The recommended approach is to **re-train** excluding `ID`.

## 🧪 Pipeline Training (Notebook)

File: `MachineAssigment.ipynb`  
General steps:
1. Load the `.xls` (header=1) and **rename** key columns (`default`, `sex`, `education`, `marriage`, `age`, `limit_bal`).
2. **Normalize categories** (e.g., `education` {0,5,6} → 4; `marriage` 0 → 3).
3. Separate **categorical** (`sex`, `education`, `marriage`, `PAY_0..PAY_6`) and **numerical** (rest).
4. **ColumnTransformer**:
   - Categorical: `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`
   - Numerical: `SimpleImputer(median)`
5. Pipeline = `preprocess` + `DecisionTreeClassifier`.
6. Stratified Train/Test split; metrics: **accuracy**, **F1**, **ROC-AUC**, **classification report**.
7. Export with `joblib.dump(..., "cc_default_pipeline.pkl")`.

## 🛠️ Troubleshooting

- **Error reading .xls**:  
  `ImportError: Missing optional dependency 'xlrd'`  
  → `pip install xlrd==2.0.1`

- **Error reading .xlsx**:  
  → `pip install openpyxl==3.1.5`

- **Error loading .pkl** with `_RemainderColsList`**:**  
  Caused by **version mismatch** of `scikit-learn`.  
  Solutions:
  - Use the **same version** for training and the app (here fixed to `1.5.1`).  
  - Re-train the pipeline with the app’s version and re-export.

- **“columns are missing: {'ID'}”**:  
  The `.pkl` expects `ID`. The app already creates the column with 0 if missing; still, it’s better to **re-train** without `ID`.


