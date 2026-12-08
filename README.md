# HR Data Cleaning and Preparation using MySQL

## Project Overview
This project focuses on cleaning, transforming, and validating HR employee data using **MySQL**. The objective is to convert raw and inconsistent employee records into a structured, reliable dataset suitable for HR analytics and reporting.

The project uses a simulated HR dataset containing employee information, salary details, performance metrics, attendance, training hours, and attrition status.

## Dataset Description
The original dataset contains **311 employee records** with the following attributes:

- Employee ID and Name
- Age and Gender
- Department and Job Role
- Location and Hire Date
- Employment Type
- Annual Salary
- Performance Rating
- Attendance Percentage
- Training Hours
- Promotion History
- Attrition Status
- Email Address

## Data Cleaning Process

The following SQL operations were performed:

1. **Duplicate Removal:** Identified and removed exact duplicate records.
2. **Employee ID Validation:** Resolved duplicate employee IDs.
3. **Missing Value Handling:** Used median imputation for missing numerical values.
4. **Data Standardization:** Standardized department, gender, and employment type values.
5. **Data Type Correction:** Corrected date and numerical data types.
6. **Email Validation:** Checked and standardized email formats.
7. **Invalid Record Handling:** Removed records with missing or invalid hire dates.
8. **Data Validation:** Performed consistency and completeness checks.

## Key Results

| Metric | Result |
|---|---:|
| Original Records | 311 |
| Exact Duplicates Removed | 7 |
| Duplicate Employee IDs Resolved | 4 |
| Invalid Records Excluded | 4 |
| Final Cleaned Records | 296 |
| Data Quality Checks | 15 |

## Tools and Technologies
- **MySQL 8.0** – Data cleaning and transformation
- **SQL** – Data validation, aggregation, and manipulation
- **CSV** – Raw and cleaned datasets
- **MySQL Workbench** – SQL development environment

## Repository Contents

- `hr_employee_data_raw.csv` – Original employee dataset
- `hr_employee_data_cleaned.csv` – Cleaned employee dataset
- `clean_hr_data_mysql.sql` – SQL script containing cleaning queries with comments
- `hr_cleaning_log.csv` – Documentation of cleaning operations
- `hr_validation_summary.csv` – Data quality validation results
- `HR_Week1_Methodology_Report.pdf` – Project methodology and documentation

## Skills Demonstrated
- SQL Data Cleaning
- Data Transformation
- Handling Missing Values
- Duplicate Detection
- Data Standardization
- Data Validation
- HR Data Preparation

## Conclusion
This project provided practical experience in preparing real-world-style HR datasets using MySQL. It demonstrates how SQL can be used to identify data quality issues, clean inconsistent records, and prepare structured data for further analysis and business reporting.

**Note:** The dataset used in this project is simulated and does not contain actual employee information.
