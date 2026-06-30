# 💳 Credit Card Fraud Detection using Machine Learning

An end-to-end machine learning project for detecting fraudulent credit card transactions using a highly imbalanced real-world dataset. This project covers the complete workflow from exploratory data analysis and feature engineering to model comparison and production deployment considerations.

---

## 📌 Project Overview

Credit card fraud detection is a classic anomaly detection problem where fraudulent transactions represent only a tiny fraction of all transactions. Because of this extreme class imbalance, traditional accuracy is a poor evaluation metric.

This project demonstrates how to build and evaluate fraud detection models using:

- Exploratory Data Analysis (EDA)
- Feature Engineering
- Logistic Regression
- Random Forest
- XGBoost
- Precision-Recall evaluation
- Threshold tuning
- Production deployment concepts

---

## 📂 Dataset

The project uses the **Credit Card Fraud Detection Dataset** containing transactions made by European cardholders in September 2013.

### Dataset Statistics

- **Transactions:** 284,807
- **Fraud Cases:** 492
- **Fraud Rate:** 0.17%
- **Features:** 31

### Feature Description

| Feature | Description |
|----------|-------------|
| V1–V28 | PCA-transformed anonymized features |
| Time | Seconds elapsed since first transaction |
| Amount | Transaction value |
| Class | Target label (0 = Legitimate, 1 = Fraud) |

The original transaction information has been anonymized using PCA to preserve customer privacy.

---

# 🚀 Project Workflow

## 1. Data Cleaning

- Checked missing values
- Removed duplicate transactions
- Verified class distribution

---

## 2. Exploratory Data Analysis

The notebook explores:

- Class imbalance
- Transaction amount distributions
- Time-of-day transaction patterns
- Feature correlations
- Fraud statistics

Generated visualizations include:

- Class imbalance plot
- Amount distribution
- Time pattern visualization
- Feature correlation chart

---

## 3. Feature Engineering

Two additional features were created:

### Hour

Extracted from the `Time` feature to capture daily transaction behavior.

```python
Hour = (Time % 86400) / 3600
```

### Log-transformed Amount

```python
Amount_log = log(1 + Amount)
```

The logarithmic transformation reduces skew caused by extremely large transactions.

### Scaling

RobustScaler was used because it is less sensitive to outliers than StandardScaler.

---

## 4. Machine Learning Models

Three supervised learning algorithms were compared.

| Model | Imbalance Handling |
|---------|-------------------|
| Logistic Regression | `class_weight='balanced'` |
| Random Forest | `class_weight='balanced'` |
| XGBoost | `scale_pos_weight` |

---

## 5. Evaluation Metrics

Because the dataset is extremely imbalanced, the project focuses on:

- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC (Average Precision)

instead of overall accuracy.

Each model produces:

- Classification report
- Confusion matrix
- ROC Curve
- Precision-Recall Curve

---

## 6. Threshold Tuning

Instead of relying on the default prediction threshold (0.5), different thresholds are evaluated to demonstrate the tradeoff between:

- Catching more fraud (Recall)
- Reducing false alarms (Precision)

This reflects how fraud detection systems are configured in real-world banking environments.

---

## 7. Feature Importance

The project analyzes which variables contribute most to fraud prediction using XGBoost feature importance.

This helps explain what the model learns despite the anonymized PCA features.

---

## 8. Production Considerations

The notebook also discusses how a fraud detection model would be deployed in production, including:

- Real-time transaction scoring
- Feature engineering during inference
- Model serving
- Threshold-based routing
- Drift monitoring
- Scheduled retraining
- Scalability
- Streaming pipelines
- Review queues

It also explains why supervised classification is commonly combined with anomaly detection methods in production systems.

---

# 📈 Generated Visualizations

The notebook produces several plots including:

- Class imbalance
- Transaction amount distribution
- Transaction timing patterns
- Feature correlations
- ROC Curves
- Precision-Recall Curves
- Feature importance
- Threshold tuning

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

---

# 📦 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/credit-card-fraud-detection.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook
```

---

# 📊 Key Results

- Successfully handled an extremely imbalanced dataset (0.17% fraud).
- Demonstrated why accuracy is misleading for fraud detection.
- Engineered additional features from raw transaction data.
- Compared three popular machine learning algorithms.
- XGBoost achieved the strongest Precision-Recall performance.
- Showed how threshold selection impacts business outcomes.
- Discussed real-world deployment architecture and scalability.

---

# 📚 Future Improvements

- Hyperparameter optimization
- Isolation Forest
- Autoencoders
- LightGBM
- Explainability using SHAP
- Cross-validation
- Real-time API deployment using FastAPI
- Docker containerization
- MLflow model tracking
- Kafka streaming pipeline

---

# 📜 License

This project is intended for educational and research purposes.

---

## 👨‍💻 Author

Developed as an end-to-end machine learning project demonstrating fraud detection techniques on highly imbalanced financial transaction data.
