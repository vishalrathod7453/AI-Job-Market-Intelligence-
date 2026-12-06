# 📊 AI Job Market Intelligence & Predictive Analytics

### SQL | Python | Tableau | Machine Learning | Streamlit

**An End-to-End Data Analytics & Machine Learning Project to Explore AI Job Demand, Salary Trends, Technical Skills, and Hiring Intelligence.**

---

## 📌 1. Project Overview

The AI and technology job market is evolving rapidly. Organizations and job seekers need reliable insights into job demand, salary patterns, technical skill requirements, hiring urgency, and workforce trends.

**AI Job Market Intelligence & Predictive Analytics** is an integrated Data Analyst and Data Science project designed to transform raw job-market data into meaningful business insights.

This project uses SQL for business analysis, Python for data cleaning and exploratory data analysis, Tableau for interactive dashboards, and Machine Learning for predictive intelligence.

The project aims to understand:

- Which countries and industries have the highest AI job demand?
- Which technical skills are most frequently required?
- How do salary levels change with experience?
- Which job roles offer the highest compensation?
- How does remote work influence job opportunities?
- Which job postings have high hiring urgency?
- Can Machine Learning predict salary and hiring urgency?

**Main Objective:** Convert raw AI job-market data into actionable insights that support recruitment planning, career decisions, workforce analysis, and data-driven business strategies.

## 📊 2. Dataset Information

**Dataset Name:** AI Job Market Dataset.csv

| Dataset Information |       Details |
| ------------------- | ------------: |
| Total Records       |        10,345 |
| Total Features      |            19 |
| Job Titles          |             6 |
| Countries           |             7 |
| Industries          |             6 |
| Experience Levels   |             3 |
| Data Coverage       |     2020–2026 |
| Minimum Salary      |       $45,083 |
| Maximum Salary      |      $204,143 |
| Missing Values      | None observed |

### Important Dataset Features

| Category            | Features                              |
| ------------------- | ------------------------------------- |
| Job Information     | Job Title, Job Openings               |
| Company Information | Company Size, Company Industry        |
| Location            | Country                               |
| Experience          | Experience Level, Years Experience    |
| Education           | Education Level                       |
| Work Arrangement    | Remote Type                           |
| Salary              | Salary                                |
| Technical Skills    | Python, SQL, ML, Deep Learning, Cloud |
| Recruitment         | Hiring Urgency                        |
| Time Analysis       | Job Posting Month, Job Posting Year   |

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

**KPIs:**

- Total Job Postings
- Total Job Openings
- Average Salary
- High Urgency Jobs

**Visualizations & Business Questions:**

| Chart Name             | Business Question                                        |
| ---------------------- | -------------------------------------------------------- |
| KPI Cards              | What is the overall size and value of the AI job market? |
| Filled World Map       | Which countries have the highest AI job demand?          |
| Line Chart             | How has AI job demand changed over time?                 |
| Horizontal Bar Chart   | Which AI job titles have the highest number of postings? |
| Donut Chart            | What percentage of jobs are Remote, Hybrid, and On-site? |
| Industry Ranking Chart | Which industries generate the highest AI hiring demand?  |

### Dashboard 2: Salary & Experience Analytics

**Objective:** Analyze salary distribution and understand the relationship between experience and compensation.

**KPIs:**

- Average Salary
- Median Salary
- Highest Salary
- Lowest Salary

**Visualizations & Business Questions:**

| Chart Name            | Business Question                                                     |
| --------------------- | --------------------------------------------------------------------- |
| Histogram             | How are salaries distributed across AI job opportunities?             |
| Box Plot              | How does salary vary across experience levels?                        |
| Scatter Plot          | What relationship exists between years of experience and salary?      |
| Heat Map              | Which countries offer the highest salaries for each experience level? |
| Bar Chart             | How does company size influence AI salaries?                          |
| Comparative Bar Chart | Does education level affect salary?                                   |

### Dashboard 3: Technical Skills Demand Analysis

**Objective:** Identify the most valuable technical skills required in the AI job market.

**KPIs:**

- Python Demand %
- SQL Demand %
- Machine Learning Demand %
- Cloud Demand %

**Visualizations & Business Questions:**

| Chart Name                   | Business Question                                                      |
| ---------------------------- | ---------------------------------------------------------------------- |
| Horizontal Stacked Bar Chart | Which technical skills are most demanded across AI jobs?               |
| Heat Map                     | Which skills are most required for each job title?                     |
| Treemap                      | Which skills dominate the AI job market?                               |
| Side-by-Side Bar Chart       | How does Python demand compare with SQL, ML, Deep Learning, and Cloud? |
| Radar Chart                  | Which AI roles require the strongest combination of technical skills?  |
| Skill Combination Matrix     | Which technical skills are most commonly required together?            |

### Dashboard 4: Hiring Intelligence & Recruitment Analytics

**Objective:** Analyze hiring urgency, recruitment patterns, and workforce opportunities.

**KPIs:**

- High Urgency Jobs
- Total Openings
- Average Openings per Job
- Remote Hiring %

**Visualizations & Business Questions:**

| Chart Name            | Business Question                                                          |
| --------------------- | -------------------------------------------------------------------------- |
| Bar Chart             | Which industries have the highest number of urgent hiring positions?       |
| Stacked Bar Chart     | How does hiring urgency vary across company sizes?                         |
| Monthly Trend Chart   | How does hiring urgency change throughout the year?                        |
| Comparative Bar Chart | Which experience levels receive the most remote opportunities?             |
| Packed Bubble Chart   | Which company sizes create the greatest number of job openings?            |
| Filled Map            | Which countries have the largest number of immediate hiring opportunities? |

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


## * Connect with me $ Link
<p align="center">
  <a href="https://7nkdmwur7rvmpdeqp47ufb.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Dashboard-Open_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Dashboard" />
  </a>
  <img src="https://img.shields.io/badge/Python-Analytics-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/SQL-Database-4479A1?style=for-the-badge&logo=mysql&logoColor=white" alt="SQL" />
  <img src="https://img.shields.io/badge/Tableau-Visualization-E97627?style=for-the-badge&logo=tableau&logoColor=white" alt="Tableau" />
  <img src="https://img.shields.io/badge/Machine_Learning-Predictive_AI-8A2BE2?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Machine Learning" />
</p>
