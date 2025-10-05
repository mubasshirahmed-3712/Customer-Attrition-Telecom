# 📡 Customer Attrition Prediction – Telecom Sector

> **Predict customer churn with ML-powered insights in the Telecom domain**  
> Built with ❤️ by **Mubasshir Ahmed**

---

## 🛠️ Tech Stack
![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-App-lightgrey?logo=flask)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-GradientBoosting-green)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-red?logo=plotly)

---

## 🎥 Demo
<p align="center">
  <img src="results/UI_Overview.gif" alt="App Demo" width="700"/>
</p>

---

## 📂 Project Overview
Telecom companies face high costs when customers leave (churn).  
This project uses **machine learning** to predict whether a customer is likely to churn, based on their demographics, services, and payment behavior.

**Key Highlights:**
- End-to-end ML pipeline (`.ipynb` + Flask app)
- Preprocessing with `ColumnTransformer` (Scaling + OneHot)
- Multiple models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost
- Evaluation with **Accuracy, Precision, Recall, F1, ROC-AUC**
- Interactive Flask web app with modern UI
- Deployment-ready structure

---

## 📊 Dataset
**Telco-Customer-Churn.csv**  
- 📦 7043 rows × 21 columns  
- 🎯 Target: `Churn` (Yes/No → 1/0)  
- Features: Demographics (gender, senior citizen, dependents), Services (phone, internet, streaming), Billing (monthly charges, contract, payment method)

---

## 🔎 Workflow
1. Data Cleaning & Transformation  
2. Exploratory Data Analysis (EDA)  
3. Preprocessing with ColumnTransformer  
4. Model Training (LogReg, RF, GB, XGB)  
5. Model Evaluation (metrics, plots)  
6. Best Model Export → `app/models/best_model.pkl`  
7. Flask App with UI (forms + results)  
8. Results visualization + comparison  

---

## 🏆 Model Performance

| Model   | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---------|----------|-----------|--------|----------|---------|
| **GB**  | **0.806** | 0.674     | 0.524  | 0.589    | **0.843** |
| LogReg  | 0.738    | 0.504     | **0.783** | 0.614    | 0.841   |
| XGB     | 0.793    | 0.636     | 0.513  | 0.568    | 0.838   |
| RF      | 0.781    | 0.616     | 0.468  | 0.532    | 0.822   |

✅ **Gradient Boosting (GB)** achieved the best tradeoff (F1 & ROC-AUC).

---

## 📈 Visualizations

<p align="center">
  <img src="results/confusion_matrix.png" width="250"/>
  <img src="results/roc_curve.png" width="250"/>
  <img src="results/feature_importance.png" width="250"/>
</p>

<p align="center">
  <img src="results/target_balance.png" width="250"/>
  <img src="results/correlation_heatmap.png" width="250"/>
</p>

---

## 🗂️ Project Structure
```bash
10_Customer_Attrition_Telecom/
├─ app/
│  ├─ models/            # Saved ML pipeline (best_model.pkl)
│  ├─ static/            # styles.css
│  ├─ templates/         # index.html, results.html
│  └─ app.py             # Flask application
├─ data/
│  └─ Telcom-Customer-Churn.csv
├─ notebook/
│  └─ customer_attrition_telecom.ipynb
├─ results/
│  ├─ confusion_matrix.png
│  ├─ correlation_heatmap.png
│  ├─ feature_importance.png
│  ├─ metrics.json
│  ├─ metrics_table.csv
│  ├─ target_balance.png
│  ├─ roc_curve.png
│  └─ UI_Overview.gif
└─ requirements.txt
```

---

## 🚀 Getting Started

Clone the repo:
```bash
git clone https://github.com/mubasshirahmed-3712/Customer-Attrition-Telecom.git
cd Customer-Attrition-Telecom
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run Flask app:
```bash
cd app
python app.py
```
Visit: **http://127.0.0.1:5000**

---

## 🌍 Deployment
- Ready for **Streamlit Cloud** or **Render/Heroku** deployment.  
- Flask entry: `app/app.py`  
- Example: `telecom-churn.streamlit.app` (future setup)

---

## 🙋 Author
**Mubasshir Ahmed**  
📌 Aspiring Data Scientist | ML Enthusiast | Full Stack DS Learner  
🔗 [GitHub](https://github.com/mubasshirahmed-3712) | [LinkedIn](https://www.linkedin.com/in/mubasshir-ahmed/)  

---

✨ If you liked this project, don’t forget to **⭐ star the repo**!
