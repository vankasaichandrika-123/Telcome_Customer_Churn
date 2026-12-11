# 🚀 AI Customer Retention & Churn Prediction

### End-to-End Machine Learning Project | Python | Scikit-learn | Flask

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python\&logoColor=white)" alt="Python"/>   \<img src="[https://img.shields.io/badge/Machine-Learning-orange](https://img.shields.io/badge/Machine-Learning-orange)" alt="Machine Learning"/>   \<img src="[https://img.shields.io/badge/Framework-Flask-black?logo=flask](https://img.shields.io/badge/Framework-Flask-black?logo=flask)" alt="Flask"/>   \<img src="[https://img.shields.io/badge/Library-Scikit--learn-F7931E?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Library-Scikit--learn-F7931E?logo=scikitlearn\&logoColor=white)" alt="Scikit-learn"/>   \<img src="[https://img.shields.io/badge/Data-Analysis-blue](https://img.shields.io/badge/Data-Analysis-blue)" alt="Data Analysis"/>   \<img src="[https://img.shields.io/badge/Deployment-Render-purple](https://img.shields.io/badge/Deployment-Render-purple)" alt="Render"/> \</p>

\<p align="center">   \<b>Predict customer churn using Machine Learning and help telecom businesses improve customer retention.\</b> \</p>

---

## 📌 Project Overview

Customer churn is one of the major challenges faced by telecommunication companies. Losing customers can negatively impact revenue and business growth.

This project focuses on developing an **end-to-end Customer Churn Prediction system** using Python and Machine Learning.

The application analyzes customer demographic information, account details, service subscriptions, contract types, and billing information to predict whether a customer is likely to leave the company.

The trained Machine Learning model is integrated with a Flask web application where users can enter customer details and receive real-time predictions.

### 🎯 Project Objectives

- Analyze customer behavior and identify churn patterns.
- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess customer data.
- Apply feature engineering and categorical encoding.
- Build and evaluate Machine Learning classification models.
- Develop a web application using Flask.
- Deploy the application using Render.

---

## 🛠️ Technology Stack

| Category             | Technologies                                                                                                                     |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Programming Language | Python                                                                                                                           |
| Data Manipulation    | Pandas, NumPy                                                                                                                    |
| Data Visualization   | Matplotlib, Seaborn                                                                                                              |
| Machine Learning     | Scikit-learn                                                                                                                     |
| Algorithms           | Random Forest, Logistic Regression, Decision Tree, SVM, KNN, Gradient Boosting, AdaBoost, Naive Bayes, XGBoost (experimentation) |
| Data Preprocessing   | Missing Value Handling, One-Hot Encoding, StandardScaler                                                                         |
| Backend              | Flask                                                                                                                            |
| Frontend             | HTML, CSS, Jinja2                                                                                                                |
| Model Deployment     | Render                                                                                                                           |
| Version Control      | Git, GitHub                                                                                                                      |

---

## 📂 Dataset Information

**Dataset:** Telco Customer Churn Dataset

The dataset contains customer information related to:

- Customer demographics
- Customer tenure
- Internet and phone services
- Contract information
- Payment methods
- Monthly charges
- Total charges
- Customer churn status

**Target Variable:** `Churn`

| Value | Description              |
| ----- | ------------------------ |
| Yes   | Customer has churned     |
| No    | Customer has not churned |

The target variable is used for supervised binary classification.

---

## ⚙️ End-to-End Machine Learning Workflow

### 1. Data Collection

- Load the Telco Customer Churn CSV dataset.
- Understand the dataset structure and features.
- Inspect rows, columns and data types.

### 2. Exploratory Data Analysis (EDA)

- Analyze customer demographics.
- Explore customer tenure and billing information.
- Identify churn patterns.
- Analyze relationships between customer features and churn.

### 3. Data Preprocessing

- Handle missing values.
- Convert TotalCharges into numeric format.
- Remove irrelevant customer identifiers.
- Separate independent and dependent variables.

### 4. Feature Engineering

- Select relevant customer features.
- Apply One-Hot Encoding to categorical variables.
- Apply StandardScaler to numerical variables.
- Prepare the feature matrix for Machine Learning.

### 5. Model Building

Experiment with different classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Naive Bayes
- AdaBoost
- Gradient Boosting
- XGBoost

The current Flask implementation uses a Scikit-learn preprocessing pipeline with a Random Forest Classifier.

### 6. Model Evaluation

Evaluate classification models using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

Model selection should consider both overall performance and the ability to identify customers who are likely to churn.

### 7. Flask Web Application

Develop an interactive web application using Flask.

Users can:

- Enter customer information.
- Select customer service details.
- Submit customer information.
- Get a churn prediction.
- View the estimated churn probability.

### 8. Deployment

Deploy the Flask application using Render and manage project source code through GitHub.

---

## 🧠 Machine Learning Model

**Algorithm:** Random Forest Classifier (current Flask implementation)

Random Forest is an ensemble learning algorithm that combines multiple decision trees to perform classification.

It is used to identify patterns in customer data and predict customer churn.

**Model Configuration:**

- Number of estimators: 300
- Random state: 42
- Class weight: Balanced
- Maximum parallel processing: Enabled

The model is integrated into a Scikit-learn Pipeline containing preprocessing and classification steps.

---

## 📊 Model Evaluation Metrics

| Metric           | Purpose                                                          |
| ---------------- | ---------------------------------------------------------------- |
| Accuracy         | Measures overall correct predictions                             |
| Precision        | Measures how many predicted churn cases are actually churn cases |
| Recall           | Measures how many actual churn cases are correctly identified    |
| F1-Score         | Balances precision and recall                                    |
| Confusion Matrix | Shows correct and incorrect classifications                      |
| ROC-AUC          | Measures the model's ability to distinguish between classes      |

*Actual evaluation scores should be added after testing the model on an independent test dataset.*

---

## 🖥️ Application Interface

The Flask application provides a customer input form with the following sections:

1. Customer Information
2. Demographics and Services
3. Contract and Billing
4. Churn Prediction Results

**Application Output:**

- Customer is likely to churn.
- Customer is unlikely to churn.
- Estimated churn probability in percentage.

---

## 📁 Project Structure

```text
AI-Customer-Retention-Prediction/
│
├── app.py
│
├── main.py
│
├── requirements.txt
│
├── Procfile
│
├── Telco-Customer-Churn.csv
│
├── templates/
│   └── index.html
│
├── plots/
│
├── logs/
│
└── README.md
```

---

## 🚀 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/vankasaichandrika-123/Telcome_Customer_Churn.git
```

### Step 2: Navigate to Project Directory

```bash
cd Telcome_Customer_Churn
```

### Step 3: Create Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run Flask Application

```bash
python app.py
```

### Step 7: Open Browser

```text
http://127.0.0.1:5000
```

---

## 🌐 Deployment

The application can be deployed using Render.

**Build Command:**

```bash
pip install -r requirements.txt
```

**Start Command:**

```bash
gunicorn app:app
```

**Deployment Platform:** Render

**Live Application:** Add your actual Render URL here after successful deployment.

---

## 💡 Key Learning Outcomes

Through this project, I gained practical experience in:

- Developing end-to-end Machine Learning applications.
- Performing Exploratory Data Analysis.
- Data cleaning and preprocessing.
- Feature selection and feature engineering.
- Categorical encoding and numerical scaling.
- Building classification models.
- Evaluating Machine Learning performance.
- Integrating ML models with Flask.
- Developing interactive web applications.
- Managing source code using Git and GitHub.
- Deploying Python applications using Render.

---

**Saichandrika Vanka**

Aspiring Data Scientist | Machine Learning Enthusiast | Python Developer

I have a strong interest in Data Science, Machine Learning and Artificial Intelligence.

My technical interests include:

- Python Programming
- SQL
- Statistics
- Pandas and NumPy
- Exploratory Data Analysis
- Machine Learning
- Scikit-learn
- Flask
- Data Visualization

I enjoy developing practical, end-to-end Machine Learning projects that solve real-world business problems.

### 🔗 Connect With Me

- **GitHub:** [https://github.com/vankasaichandrika-123](https://github.com/vankasaichandrika-123)
- **LinkedIn:** www.linkedin.com/in/sai-chandrika-vanka

---

## ⭐ Support

If you find this project useful, please give the repository a ⭐ Star on GitHub!

**Thank you for visiting my project!**
