# Analisis Churn Pelanggan Telekomunikasi

Proyek akhir Data Mining untuk mengenali pelanggan yang berisiko churn
menggunakan Regresi Logistik, Random Forest, dan XGBoost.

## Data
Telco Customer Churn (IBM), 7.043 pelanggan.
https://github.com/IBM/telco-customer-churn-on-icp4d

## Cara menjalankan
    pip install pandas numpy matplotlib scikit-learn xgboost
    python churn_analysis.py

## Hasil utama (XGBoost, data uji)
- ROC-AUC 0,844 dan recall 80,5%
- 20% skor risiko tertinggi menjangkau 50,5% pelanggan churn
