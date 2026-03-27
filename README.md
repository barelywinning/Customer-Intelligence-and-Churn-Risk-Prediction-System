# Customer Intelligence & Churn Risk Prediction System

## Overview
This project delivers an end-to-end analytics and machine learning system designed to identify customer churn risk and quantify its impact on revenue.

It transforms raw multi-table transactional data into structured customer intelligence, enabling proactive retention strategies through predictive modeling and business-focused insights.

The system combines data engineering, behavioral analytics, and machine learning to simulate a real-world e-commerce decision pipeline.

---

## Objective
The primary objective of this project is to:

- Predict which customers are likely to churn
- Quantify the revenue at risk due to potential churn
- Understand the key behavioral drivers behind customer attrition
- Provide actionable insights to support retention strategies

---

## Dataset
This project is built using the **Brazilian E-Commerce Public Dataset (Olist)**, which contains multi-table relational data including:

- Orders
- Customers
- Order Items
- Payments
- Products

The dataset reflects real-world e-commerce operations, requiring data modeling and joins before analysis.

---

## Tech Stack
- **Python** – Data processing and machine learning
- **Pandas / NumPy** – Data manipulation and feature engineering
- **Scikit-learn** – Model training and evaluation
- **Jupyter Notebook** – Analytical workflow
- **Power BI** – Data visualization and dashboarding

---

## Project Architecture
1. Data Integration (multi-table joins)
2. Data Cleaning & Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering (RFM + behavioral + temporal)
5. Churn Label Definition
6. Model Training & Evaluation
7. Churn Prediction & Risk Scoring
8. Business Insight Generation
9. Dashboard Visualization

---

## Feature Engineering

Customer-level features were engineered to capture behavioral patterns:

### Core Features
- Recency
- Frequency
- Monetary

### Behavioral Features
- Average Order Value
- Customer Lifespan
- Average Purchase Gap

### Temporal Features
- Recent purchase activity (30/60/90 days)
- Purchase trend indicators

### Additional Features
- Category diversity
- Geographic attributes (state-level)

---

## Machine Learning Approach

### Models Used
- Logistic Regression (baseline)
- Random Forest (primary model)

### Evaluation Metrics
- ROC-AUC
- Precision / Recall
- F1 Score

These metrics were selected due to class imbalance in churn prediction problems.

---

## Key Outputs

The model generates:

- **Churn Probability** for each customer
- **Risk Segmentation** (High / Medium / Low)
- **Revenue at Risk** based on predicted churn

---

## Business Insights

- Revenue is concentrated among a small percentage of customers
- High-value customers exhibit significantly lower churn risk
- Mid-tier customers contribute meaningful revenue but show higher churn probability
- A substantial portion of revenue risk is driven by non-premium segments

---

## Dashboard Capabilities

The Power BI dashboard enables:

### Executive Summary
- Total Revenue
- Total Customers
- Churn Rate
- Revenue at Risk

### Customer Segmentation
- RFM-based segments
- Revenue contribution by segment
- Segment-wise churn rates

### Behavioral Analysis
- Cohort retention trends
- Purchase frequency and patterns

### Churn Prediction (ML Layer)
- Churn probability distribution
- Risk segmentation
- Revenue at risk by segment
- Feature importance visualization

---

## Deliverables

- Processed customer-level dataset
- Machine learning model for churn prediction
- Risk-scored customer dataset
- Segment-level revenue and churn analysis
- Interactive Power BI dashboard


---

## Key Takeaways

This project demonstrates the ability to:

- Work with multi-table relational datasets
- Engineer meaningful customer-level features
- Build and evaluate predictive machine learning models
- Translate model outputs into business insights
- Bridge analytics and decision-making through dashboards

---

## Context

This project reflects a real-world use case in e-commerce and retail, where understanding customer behavior and predicting churn is critical for revenue stability and growth.

The focus is on building a complete pipeline that connects data, machine learning, and business decision-making.
