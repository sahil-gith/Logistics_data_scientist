# Logistics Data Collection and Cleaning – 100 Orders

## Project Overview
This project focuses on collecting, sampling, cleaning, and validating logistics and e-commerce order data using Python and Pandas.

The project uses the Brazilian E-Commerce Public Dataset by Olist to create a structured sample of 100 unique orders and their related records. The objective is to prepare reliable, analysis-ready datasets by addressing data quality issues and maintaining consistency across related tables.

## Objectives
- Collect and organize raw e-commerce logistics data.
- Select a reproducible sample of exactly 100 unique orders.
- Extract related customer, product, seller, payment, and review records.
- Identify and handle missing values and duplicate records.
- Standardize text fields and data formats.
- Validate relationships between datasets.
- Generate clean CSV files for further analysis.

## Tools and Technologies
- **Python** – Data processing and automation
- **Pandas** – Data manipulation and cleaning
- **NumPy** – Data operations
- **VS Code** – Development environment
- **CSV** – Data storage and exchange
- **GitHub** – Version control and project documentation

## Dataset
**Source:** [Brazilian E-Commerce Public Dataset by Olist – Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The project uses the following seven datasets:

1. Orders
2. Customers
3. Order Items
4. Order Payments
5. Order Reviews
6. Products
7. Sellers

## Project Structure

```text
Logistics_100_Orders_Project/
│
├── data/
│   ├── raw/                 # Original source CSV files
│   ├── sample_raw/          # Sampled source datasets
│   └── processed/           # Cleaned datasets
│
├── scripts/
│   └── logistics_100_orders.py
│
├── reports/
│   ├── data_quality_report.csv
│   ├── validation_report.csv
│   └── chronology_report.csv
│
├── requirements.txt
├── README.md
└── Week_1_Logistics_100_Orders_Report.docx
```

## Data Cleaning and Processing
The Python script is designed to perform the following operations:

- Remove duplicate order records.
- Select 100 unique orders using a fixed random seed.
- Filter related records using order IDs and customer IDs.
- Standardize text columns and order status values.
- Handle missing and inconsistent data.
- Convert date and time columns into appropriate formats.
- Check referential consistency across related datasets.
- Generate validation and data quality reports.

## How to Run the Project

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd Logistics_100_Orders_Project
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add the original Olist CSV files**

Place the seven source CSV files inside:

```text
data/raw/
```

**5. Execute the Python script**

```bash
python scripts/logistics_100_orders.py
```

## Expected Outputs
After successful execution, the script is designed to generate:

- Sampled raw datasets containing records related to the selected 100 orders.
- Cleaned and processed CSV datasets.
- Data quality report.
- Validation report.
- Chronology report.

## Key Learning Outcomes
- Practical experience with data collection and preprocessing.
- Working with multiple related datasets.
- Data cleaning using Python and Pandas.
- Handling missing values and duplicate records.
- Data validation and quality checks.
- Preparing structured datasets for business intelligence and analytics.

## Future Improvements
- Perform exploratory data analysis (EDA).
- Build interactive dashboards using Power BI.
- Load cleaned datasets into MySQL or Snowflake.
- Analyze delivery performance and order trends.
- Identify patterns in customer purchasing behavior.

## Author
**Sahil Gupta**

Aspiring Data Analyst | Python | SQL | Power BI | Excel

