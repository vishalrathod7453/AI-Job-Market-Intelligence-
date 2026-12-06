# 📊 AI Job Market Intelligence & Predictive Analytics

### SQL | Python | Tableau | Machine Learning | Streamlit

**An End-to-End Data Analytics & Machine Learning Project to Explore AI Job Demand, Salary Trends, Technical Skills, and Hiring Intelligence.**

\<p align="center">
&#x20; \<a href="[https://7nkdmwur7rvmpdeqp47ufb.streamlit.app/](https://7nkdmwur7rvmpdeqp47ufb.streamlit.app/)">
&#x20;   \<img src="[https://img.shields.io/badge/🚀\_Live_Dashboard-Open_App-FF4B4B?style=for-the-badge](https://img.shields.io/badge/🚀_Live_Dashboard-Open_App-FF4B4B?style=for-the-badge)" />
&#x20; \</a>
&#x20; \<img src="[https://img.shields.io/badge/Python-Analytics-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-Analytics-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/SQL-Database-4479A1?style=for-the-badge&logo=mysql&logoColor=white](https://img.shields.io/badge/SQL-Database-4479A1?style=for-the-badge\&logo=mysql\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Tableau-Visualization-E97627?style=for-the-badge&logo=tableau&logoColor=white](https://img.shields.io/badge/Tableau-Visualization-E97627?style=for-the-badge\&logo=tableau\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Machine_Learning-Predictive_AI-8A2BE2?style=for-the-badge](https://img.shields.io/badge/Machine_Learning-Predictive_AI-8A2BE2?style=for-the-badge)" />
\</p>

---

## 📌 1. Project Overview

The AI and technology job market is evolving rapidly. Organizations and job seekers need reliable insights into job demand, salary patterns, technical skill requirements, hiring urgency, and workforce trends.

**AI Job Market Intelligence & Predictive Analytics** is an integrated Data Analyst and Data Science project designed to transform raw job-market data into meaningful business insights.

This project uses SQL for business analysis, Python for data cleaning and exploratory data analysis, Tableau for interactive dashboards, and Machine Learning for predictive intelligence.

**Main Objective:** Convert raw AI job-market data into actionable insights that support recruitment planning, career decisions, workforce analysis, and data-driven business strategies.

## 📊 2. Dataset Information

**Dataset Name:** AI Job Market Dataset.csv

*Dataset statistics are based on the supplied project dataset. The dataset's coverage and limitations should be considered when interpreting findings.*

## 🛠️ 3. Technology Stack

| Technology   | Purpose                                      |
| ------------ | -------------------------------------------- |
| Python       | Data processing and analytics                |
| Pandas       | Data cleaning and manipulation               |
| NumPy        | Numerical calculations                       |
| Matplotlib   | Data visualization                           |
| Seaborn      | Statistical visualization                    |
| SQL / MySQL  | Business queries and database analysis       |
| Tableau      | Interactive business intelligence dashboards |
| Scikit-learn | Machine Learning                             |
| XGBoost      | Advanced predictive modeling (optional)      |
| Streamlit    | Interactive web application                  |
| Plotly       | Interactive visualizations                   |
| Git & GitHub | Version control and project management       |

## 🔄 4. End-to-End Project Architecture

```text
              RAW AI JOB MARKET DATA
                       |
                       ▼
                DATA INGESTION
                 CSV / Dataset
                       |
                       ▼
              DATA CLEANING (PYTHON)
          Pandas | NumPy | Validation
                       |
                       ▼
                SQL ANALYTICS
        Queries | Joins | CTEs | Windows
                       |
                       ▼
             EXPLORATORY DATA ANALYSIS
          Trends | Correlation | Outliers
                       |
             ┌─────────┴──────────┐
             ▼                    ▼
       TABLEAU BI             FEATURE ENGINEERING
     4 INTERACTIVE                 |
      DASHBOARDS                   ▼
                          MACHINE LEARNING
                         ┌────────┴────────┐
                         ▼                 ▼
                   SALARY MODEL       URGENCY MODEL
                   REGRESSION         CLASSIFICATION
                         |                 |
                         └────────┬────────┘
                                  ▼
                         MODEL EVALUATION
                                  |
                                  ▼
                         STREAMLIT APP
                                  |
                                  ▼
                     BUSINESS INSIGHTS &
                       PREDICTIVE RESULTS
```

## 📈 5. Tableau – Interactive Dashboard Development

The Tableau component is organized into four separate dashboards. Each dashboard answers specific business questions and provides interactive analytical insights.

### Dashboard 1: AI Job Market Overview

**Objective:** Understand the overall AI job market and identify major hiring trends.

### Dashboard 2: Salary & Experience Analytics

**Objective:** Analyze salary distribution and understand the relationship between experience and compensation.

**KPIs:**                              |

### Dashboard 3: Technical Skills Demand Analysis

**Objective:** Identify the most valuable technical skills required in the AI job market.

**KPIs:**

### Dashboard 4: Hiring Intelligence & Recruitment Analytics

**Objective:** Analyze hiring urgency, recruitment patterns, and workforce opportunities.

### Tableau Interactive Features

- Dynamic filters for country, job title, industry, and experience level.
- Interactive chart-to-chart filtering.
- KPI cards and dynamic titles.
- Custom tooltips.
- Drill-down analysis.
- Consistent dark navy and purple dashboard theme.
- Four-dashboard navigation.

## 🐍 6. Python – Data Analytics & EDA

Python is used to prepare the dataset, analyze patterns, and generate insights.

**Data Preparation:**

- Load CSV files using Pandas.
- Check duplicate records and duplicate column names.
- Validate missing values.
- Handle incorrect data types.
- Identify invalid salary and experience values.
- Standardize categorical variables.

**Exploratory Data Analysis:**

- Salary distribution and outlier analysis.
- Job demand by country and industry.
- Job postings by experience level.
- Technical skill demand analysis.
- Salary versus years of experience.
- Remote versus hybrid versus on-site comparison.
- Hiring urgency distribution.
- Correlation and association analysis.

**Feature Engineering:**

- Total technical skill count.
- Experience bands.
- Posting date features.
- Binary skill indicators.
- Encoded categorical variables.

## 🧠 7. Machine Learning – Predictive Intelligence

The project defines two supervised Machine Learning problems.

### Model 1: AI Job Salary Prediction

**Problem Type:** Regression

**Target Variable:** Salary

**Objective:** Predict expected salary using job characteristics and experience information.

**Input Features:**

- Job Title
- Country
- Company Industry
- Company Size
- Experience Level
- Years Experience
- Education Level
- Remote Type
- Technical Skills
- Job Openings

**Algorithms:**

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor (optional)

**Evaluation Metrics:**

- MAE
- RMSE
- R² Score

### Model 2: Hiring Urgency Prediction

**Problem Type:** Multiclass Classification

**Target Variable:** Hiring Urgency

**Objective:** Predict whether a job posting has High, Medium, or Low hiring urgency.

**Input Features:**

- Job Title
- Country
- Company Industry
- Experience Level
- Technical Skills
- Company Size
- Remote Type
- Job Openings

**Algorithms:**

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier (optional)

**Evaluation Metrics:**

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

**Model Development Strategy:**

1. Train-test splitting.
2. Data preprocessing and encoding.
3. Baseline model development.
4. Model comparison.
5. Cross-validation.
6. Hyperparameter tuning.
7. Model evaluation.
8. Feature importance analysis.

*Important: Predictive model performance and feature importance must be reported using actual experimental results. The models should not be interpreted as proving causal relationships.*

## 💡 8. Key Business Insights Expected

The analysis is designed to help stakeholders understand:

- Geographic distribution of AI job opportunities.
- High-demand job titles and industries.
- Salary differences across experience levels.
- Technical skills associated with job opportunities.
- Salary differences across work arrangements.
- Countries with strong technical skill demand.
- High-urgency recruitment patterns.
- Changes in AI hiring demand across the dataset's time period.

## 🚀 9. Live Project Application

Explore the interactive AI Job Market Analytics application:

### [🚀 Open Live Streamlit Dashboard](https://7nkdmwur7rvmpdeqp47ufb.streamlit.app/)

The application provides an interactive environment to explore job-market analytics and predictive intelligence.


The application will open in your local browser.

*Make sure the dataset and required model files are available at the paths configured in your application.*

## 📂 11. Recommended Project Structure

```text
AI-Job-Market-Intelligence/
│
├── Dataset/
│   └── AI Job Market Dataset.csv
│
├── SQL/
│   └── business_analysis.sql
│
├── Notebooks/
│   ├── Data_Cleaning.ipynb
│   ├── Exploratory_Data_Analysis.ipynb
│   └── Feature_Engineering.ipynb
│
├── Machine_Learning/
│   ├── Salary_Prediction.ipynb
│   ├── Hiring_Urgency_Classification.ipynb
│   └── Model_Evaluation.ipynb
│
├── Models/
│   ├── salary_model.pkl
│   └── urgency_model.pkl
│
├── Tableau/
│   ├── Dashboard_1_Job_Market_Overview.twbx
│   ├── Dashboard_2_Salary_Analytics.twbx
│   ├── Dashboard_3_Skills_Analysis.twbx
│   └── Dashboard_4_Hiring_Intelligence.twbx
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

*This is a recommended organization; adjust filenames to match your actual repository.*

## 🎯 12. Skills Demonstrated

| Domain           | Skills                                                  |
| ---------------- | ------------------------------------------------------- |
| Data Analytics   | Data Cleaning, EDA, KPI Analysis, Business Insights     |
| SQL              | Joins, CTEs, Subqueries, Aggregations, Window Functions |
| Python           | Pandas, NumPy, Data Processing, Automation              |
| Visualization    | Tableau, Plotly, Matplotlib, Seaborn                    |
| Machine Learning | Regression, Classification, Feature Engineering         |
| Statistics       | Correlation, Distribution, Outlier Analysis             |
| Deployment       | Streamlit, Git, GitHub                                  |

## 🔮 13. Future Enhancements

- Real-time AI job market data integration.
- Advanced salary prediction models.
- Additional job-market forecasting.
- Interactive country-level comparison.
- More detailed skill recommendation analysis.
- Automated dashboard refresh.
- Cloud deployment and model monitoring.

## ⚠️ 14. Project Limitations

- Analysis is based on the supplied dataset and its 2020–2026 coverage.
- Results may not represent the entire global job market.
- Salary values may differ from actual compensation offered by employers.
- Predictive performance depends on the quality and representativeness of the available data.
- Model predictions are estimates, not guaranteed hiring or salary outcomes.

## 👨‍💻 15. Connect With Me

**Vishal Rathod**
Data Analytics  & Data Science | Python | SQL | Tableau | Machine Learning

I am passionate about transforming raw data into meaningful business insights and developing data-driven solutions.

\<p align="left">
&#x20; \<a href="[https://www.linkedin.com/in/vishal-rathod-0a2435386/](https://www.linkedin.com/in/vishal-rathod-0a2435386/)">
&#x20;   \<img src="[https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge\&logo=linkedin\&logoColor=white)" />
&#x20; \</a>
&#x20; \<a href="[https://github.com/vishalrathod7453](https://github.com/vishalrathod7453)">
&#x20;   \<img src="[https://img.shields.io/badge/GitHub-Follow-181717?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/GitHub-Follow-181717?style=for-the-badge\&logo=github\&logoColor=white)" />
&#x20; \</a>
&#x20; \<a href="mailto\:vishalrathod7453\@gmail.com">
&#x20;   \<img src="[https://img.shields.io/badge/Email-Contact-EA4335?style=for-the-badge&logo=gmail&logoColor=white](https://img.shields.io/badge/Email-Contact-EA4335?style=for-the-badge\&logo=gmail\&logoColor=white)" />
&#x20; \</a>
&#x20; \<a href="[https://7nkdmwur7rvmpdeqp47ufb.streamlit.app/](https://7nkdmwur7rvmpdeqp47ufb.streamlit.app/)">
&#x20;   \<img src="[https://img.shields.io/badge/Streamlit-Live_Project-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Streamlit-Live_Project-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)" />
&#x20; \</a>
\</p>

---

### ⭐ If you find this project interesting, feel free to explore the live application and connect with me!

**Thank you for visiting my project!**
