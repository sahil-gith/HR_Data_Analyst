"""Clean the simulated HR raw dataset and produce audit/validation outputs.

Usage: python clean_hr_data.py
Input:  hr_employee_data_raw.csv (same folder)
Outputs:
  - hr_employee_data_cleaned.csv
  - hr_cleaning_log.csv
  - hr_validation_summary.csv
Only Python's standard library is required.
"""
from __future__ import annotations
import csv
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW_FILE = BASE / "hr_employee_data_raw.csv"
CLEAN_FILE = BASE / "hr_employee_data_cleaned.csv"
LOG_FILE = BASE / "hr_cleaning_log.csv"
VALIDATION_FILE = BASE / "hr_validation_summary.csv"

COLUMNS = [
    "Employee_ID", "Full_Name", "Age", "Gender", "Department", "Job_Role",
    "Location", "Hire_Date", "Employment_Type", "Annual_Salary_INR",
    "Performance_Rating", "Attendance_Percentage", "Training_Hours",
    "Promotion_Last_5_Years", "Attrition_Status", "Email"
]

DEPARTMENT_MAP = {
    "hr": "Human Resources", "human resources": "Human Resources",
    "finance": "Finance", "fin": "Finance",
    "it": "IT", "information technology": "IT",
    "sales": "Sales", "marketing": "Marketing",
    "operations": "Operations", "operation": "Operations",
}
GENDER_MAP = {
    "m": "Male", "male": "Male", "man": "Male",
    "f": "Female", "female": "Female", "woman": "Female",
    "non binary": "Non-binary", "non-binary": "Non-binary", "nb": "Non-binary",
}
EMPLOYMENT_MAP = {
    "full time": "Full-Time", "full-time": "Full-Time", "fulltime": "Full-Time",
    "part time": "Part-Time", "part-time": "Part-Time", "parttime": "Part-Time",
    "contract": "Contract", "contractor": "Contract",
}
YES_NO_MAP = {"y": "Yes", "yes": "Yes", "true": "Yes", "n": "No", "no": "No", "false": "No"}


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def parse_number(value: object) -> float | None:
    text = clean_text(value)
    if not text:
        return None
    text = text.replace("₹", "").replace(",", "").replace("%", "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def parse_date(value: object) -> datetime | None:
    text = clean_text(value)
    if not text:
        return None
    formats = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%b %d, %Y", "%B %d, %Y"]
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def normalize_department(value: str) -> str:
    key = clean_text(value).lower()
    return DEPARTMENT_MAP.get(key, clean_text(value).title() if key else "Unknown")


def normalize_gender(value: str) -> str:
    key = clean_text(value).lower()
    return GENDER_MAP.get(key, "Unknown")


def normalize_employment(value: str) -> str:
    key = clean_text(value).lower()
    return EMPLOYMENT_MAP.get(key, "Unknown")


def normalize_yes_no(value: str) -> str:
    key = clean_text(value).lower()
    return YES_NO_MAP.get(key, "Unknown")


def median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def write_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


if not RAW_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {RAW_FILE}")

with RAW_FILE.open(newline="", encoding="utf-8-sig") as f:
    raw_rows = list(csv.DictReader(f))

logs: list[dict] = []
def log(step: str, before: int, after: int, details: str) -> None:
    logs.append({"Step": step, "Rows_Before": before, "Rows_After": after,
                 "Rows_Affected": before - after if after <= before else after - before,
                 "Details": details})

# Step 1: trim every text value and standardize employee identifiers.
rows = []
for source in raw_rows:
    row = {k: clean_text(source.get(k, "")) for k in COLUMNS}
    row["Employee_ID"] = row["Employee_ID"].upper().replace(" ", "")
    rows.append(row)
log("Trim whitespace and normalize employee IDs", len(raw_rows), len(rows),
    "Removed leading/trailing and repeated whitespace; converted IDs to uppercase without spaces.")

# Step 2: remove exact duplicate rows (after whitespace/ID normalization).
before = len(rows)
seen = set()
unique_rows = []
for row in rows:
    key = tuple(row[c] for c in COLUMNS)
    if key not in seen:
        seen.add(key)
        unique_rows.append(row)
rows = unique_rows
log("Remove exact duplicate records", before, len(rows),
    "Kept the first occurrence of each fully identical record after basic normalization.")

# Step 3: enforce one record per Employee_ID; keep the most complete row, first on ties.
before = len(rows)
groups: dict[str, list[dict]] = defaultdict(list)
for row in rows:
    if row["Employee_ID"]:
        groups[row["Employee_ID"]].append(row)
    else:
        groups[f"__MISSING_ID_{len(groups)}"] .append(row)
rows = []
for emp_id, group in groups.items():
    if emp_id.startswith("__MISSING_ID_"):
        rows.extend(group)
    else:
        best = max(enumerate(group), key=lambda item: (sum(bool(v) for v in item[1].values()), -item[0]))[1]
        rows.append(best)
rows.sort(key=lambda r: r["Employee_ID"])
log("Resolve duplicate employee IDs", before, len(rows),
    "Retained one row per employee ID; selected the row with the most populated fields (first row on ties).")

# Step 4: normalize categorical fields and text formats.
for row in rows:
    row["Full_Name"] = clean_text(row["Full_Name"]).title()
    row["Gender"] = normalize_gender(row["Gender"])
    row["Department"] = normalize_department(row["Department"])
    row["Job_Role"] = clean_text(row["Job_Role"]).title() or "Unspecified"
    loc = clean_text(row["Location"]).title()
    row["Location"] = "Bengaluru" if loc in {"Bangalore", "Bengaluru"} else loc or "Unknown"
    row["Employment_Type"] = normalize_employment(row["Employment_Type"])
    row["Promotion_Last_5_Years"] = normalize_yes_no(row["Promotion_Last_5_Years"])
    row["Attrition_Status"] = normalize_yes_no(row["Attrition_Status"])
    row["Email"] = clean_text(row["Email"]).lower()
log("Standardize categorical and text fields", len(rows), len(rows),
    "Mapped case/abbreviation variants to standard labels; missing categories use Unknown or Unspecified.")

# Step 5: parse dates and remove records with missing/invalid critical hire dates or names/IDs.
before = len(rows)
valid_rows = []
for row in rows:
    dt = parse_date(row["Hire_Date"])
    if not row["Employee_ID"] or not row["Full_Name"] or dt is None:
        continue
    row["Hire_Date"] = dt.strftime("%Y-%m-%d")
    valid_rows.append(row)
rows = valid_rows
log("Validate critical identifiers and hire dates", before, len(rows),
    "Removed records missing employee ID, full name, or a parseable hire date; standardized dates to YYYY-MM-DD.")

# Step 6: convert numeric fields and mark invalid/out-of-range values as missing.
for row in rows:
    age = parse_number(row["Age"])
    row["Age"] = age if age is not None and 18 <= age <= 65 else None
    salary = parse_number(row["Annual_Salary_INR"])
    row["Annual_Salary_INR"] = salary if salary is not None and salary > 0 else None
    rating = parse_number(row["Performance_Rating"])
    row["Performance_Rating"] = rating if rating is not None and 1 <= rating <= 5 else None
    attendance = parse_number(row["Attendance_Percentage"])
    row["Attendance_Percentage"] = attendance if attendance is not None and 0 <= attendance <= 100 else None
    training = parse_number(row["Training_Hours"])
    row["Training_Hours"] = training if training is not None and 0 <= training <= 200 else None
log("Parse numeric fields and flag invalid ranges", len(rows), len(rows),
    "Converted numeric text; invalid age/salary/rating/attendance/training values were set to missing before imputation.")

# Step 7: impute numeric missing values with transparent rules.
# Age/performance/training use the cleaned-column median; salary/attendance use department medians.
for field in ["Age", "Performance_Rating", "Training_Hours"]:
    values = [float(r[field]) for r in rows if r[field] is not None]
    fill = median(values)
    for row in rows:
        if row[field] is None:
            row[field] = fill

for field in ["Annual_Salary_INR", "Attendance_Percentage"]:
    dept_values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            dept_values[row["Department"]].append(float(row[field]))
    overall_fill = median([float(r[field]) for r in rows if r[field] is not None])
    for row in rows:
        if row[field] is None:
            row[field] = median(dept_values[row["Department"]]) if dept_values[row["Department"]] else overall_fill

# Round/format numeric fields consistently.
for row in rows:
    row["Age"] = int(round(float(row["Age"])))
    row["Annual_Salary_INR"] = int(round(float(row["Annual_Salary_INR"])))
    row["Performance_Rating"] = round(float(row["Performance_Rating"]), 1)
    row["Attendance_Percentage"] = round(float(row["Attendance_Percentage"]), 1)
    row["Training_Hours"] = round(float(row["Training_Hours"]), 1)
log("Impute missing numeric values", len(rows), len(rows),
    "Age/performance/training: overall median; salary/attendance: department median, with overall median fallback.")

# Step 8: standardize email; synthesize placeholder address for missing/invalid email.
email_pattern = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
for row in rows:
    if not email_pattern.match(row["Email"]):
        row["Email"] = f"{row['Employee_ID'].lower()}@example.com"
log("Validate and standardize email values", len(rows), len(rows),
    "Lowercased email addresses; missing or invalid emails replaced by deterministic example.com placeholders.")

# Step 9: final ordering and serialization.
rows.sort(key=lambda r: r["Employee_ID"])
write_rows = []
for r in rows:
    out = dict(r)
    for field in ["Age", "Annual_Salary_INR", "Performance_Rating", "Attendance_Percentage", "Training_Hours"]:
        out[field] = str(out[field])
    write_rows.append(out)
write_csv(CLEAN_FILE, COLUMNS, write_rows)

# Validation checks (all should pass for the cleaned output).
ids = [r["Employee_ID"] for r in rows]
ages = [int(r["Age"]) for r in rows]
salaries = [int(r["Annual_Salary_INR"]) for r in rows]
ratings = [float(r["Performance_Rating"]) for r in rows]
attendance_vals = [float(r["Attendance_Percentage"]) for r in rows]
training_vals = [float(r["Training_Hours"]) for r in rows]
allowed_gender = {"Male", "Female", "Non-binary", "Unknown"}
allowed_dept = {"Human Resources", "Finance", "IT", "Sales", "Marketing", "Operations", "Unknown"}
allowed_emp = {"Full-Time", "Part-Time", "Contract", "Unknown"}
allowed_yesno = {"Yes", "No", "Unknown"}
checks = [
    ("Employee count", len(rows), "PASS", "Rows in cleaned dataset"),
    ("Unique employee IDs", len(set(ids)), "PASS" if len(ids) == len(set(ids)) else "FAIL", "Must equal employee count"),
    ("Missing employee IDs", sum(not v for v in ids), "PASS" if all(ids) else "FAIL", "Must be zero"),
    ("Missing full names", sum(not r["Full_Name"] for r in rows), "PASS" if all(r["Full_Name"] for r in rows) else "FAIL", "Must be zero"),
    ("Missing/invalid hire dates", sum(not parse_date(r["Hire_Date"]) for r in rows), "PASS" if all(parse_date(r["Hire_Date"]) for r in rows) else "FAIL", "Must be zero; ISO format"),
    ("Age range violations", sum(not 18 <= a <= 65 for a in ages), "PASS" if all(18 <= a <= 65 for a in ages) else "FAIL", "Expected range: 18-65"),
    ("Non-positive salaries", sum(s <= 0 for s in salaries), "PASS" if all(s > 0 for s in salaries) else "FAIL", "Must be greater than zero"),
    ("Performance rating violations", sum(not 1 <= p <= 5 for p in ratings), "PASS" if all(1 <= p <= 5 for p in ratings) else "FAIL", "Expected range: 1-5"),
    ("Attendance range violations", sum(not 0 <= a <= 100 for a in attendance_vals), "PASS" if all(0 <= a <= 100 for a in attendance_vals) else "FAIL", "Expected range: 0-100"),
    ("Training hour violations", sum(not 0 <= t <= 200 for t in training_vals), "PASS" if all(0 <= t <= 200 for t in training_vals) else "FAIL", "Expected range: 0-200"),
    ("Invalid gender categories", sum(r["Gender"] not in allowed_gender for r in rows), "PASS" if all(r["Gender"] in allowed_gender for r in rows) else "FAIL", "Allowed values: Male, Female, Non-binary, Unknown"),
    ("Invalid department categories", sum(r["Department"] not in allowed_dept for r in rows), "PASS" if all(r["Department"] in allowed_dept for r in rows) else "FAIL", "Standardized department list plus Unknown"),
    ("Invalid employment categories", sum(r["Employment_Type"] not in allowed_emp for r in rows), "PASS" if all(r["Employment_Type"] in allowed_emp for r in rows) else "FAIL", "Allowed values: Full-Time, Part-Time, Contract, Unknown"),
    ("Invalid promotion/attrition labels", sum(r["Promotion_Last_5_Years"] not in allowed_yesno or r["Attrition_Status"] not in allowed_yesno for r in rows), "PASS" if all(r["Promotion_Last_5_Years"] in allowed_yesno and r["Attrition_Status"] in allowed_yesno for r in rows) else "FAIL", "Allowed values: Yes, No, Unknown"),
    ("Invalid email values", sum(not email_pattern.match(r["Email"]) for r in rows), "PASS" if all(email_pattern.match(r["Email"]) for r in rows) else "FAIL", "Must match simple name@domain pattern"),
]
validation_rows = [{"Metric": m, "Value": v, "Status": s, "Notes": note} for m, v, s, note in checks]
write_csv(VALIDATION_FILE, ["Metric", "Value", "Status", "Notes"], validation_rows)
write_csv(LOG_FILE, ["Step", "Rows_Before", "Rows_After", "Rows_Affected", "Details"], logs)

print(f"Raw rows: {len(raw_rows)}")
print(f"Cleaned employees: {len(rows)}")
print(f"Removed during deduplication/key-date validation: {len(raw_rows) - len(rows)}")
print(f"All validation checks passed: {all(r['Status'] == 'PASS' for r in validation_rows)}")
print(f"Created: {CLEAN_FILE.name}, {LOG_FILE.name}, {VALIDATION_FILE.name}")
