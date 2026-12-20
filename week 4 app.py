"""Interactive Streamlit interface for the Week 4 HR attrition prototype.

Run from the project directory: streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "HR_Week3_Anonymized_Employee_Data.csv"
MODEL_PATH = ROOT / "artifacts" / "attrition_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "model_metrics.json"
FIGURES = ROOT / "reports" / "figures"

FEATURES = [
    "Department",
    "Job_Role",
    "Employment_Type",
    "Annual_Salary_INR",
    "Performance_Rating",
    "Attendance_Percentage",
    "Training_Hours",
    "Promotion_Last_5_Years",
    "Tenure_Years",
]

st.set_page_config(
    page_title="HR Attrition Analytics | Week 4",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


if not all(path.exists() for path in [DATA_PATH, MODEL_PATH, METRICS_PATH]):
    st.error("Project files are incomplete. Run `python train_model.py` from the project folder first.")
    st.stop()

try:
    data = load_data()
    model = load_model()
    metrics = load_metrics()
except Exception as exc:  # keep the app failure understandable for a student setup
    st.exception(exc)
    st.stop()

profile = metrics["data_profile"]
comparison = metrics["model_comparison"]
selected_name = metrics["selected_model"]
selected_metrics = comparison[selected_name]

st.markdown(
    """
    <style>
    .main-title {font-size:2rem;font-weight:750;color:#17365D;margin-bottom:0.1rem;}
    .sub-title {color:#64748b;margin-top:0.1rem;margin-bottom:1.1rem;}
    .notice {padding:0.85rem 1rem;border-left:5px solid #D9982E;background:#FFF7E6;border-radius:6px;color:#604214;}
    .metric-note {font-size:0.82rem;color:#64748b;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">HR Metrics & Predictive Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Week 4 project | Employee attrition exploration and model evaluation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="notice"><b>Important validation notice:</b> The current dataset does not support a dependable employee-level attrition predictor. '
    'The held-out ROC-AUC is below 0.50 and the selected model did not correctly identify any attrition cases at the 0.50 threshold. '
    'Treat all scores as an educational demonstration only - never as grounds for hiring, firing, promotion, compensation, discipline, or employee interventions.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Project navigation")
    st.caption("Use the tabs to explore the dataset, test a hypothetical employee profile, and review model quality.")
    st.markdown("---")
    st.markdown("**Model selected**")
    st.write(selected_name)
    st.markdown("**Inputs used**")
    st.caption("Department, job role, employment type, salary, performance rating, attendance, training hours, promotion history, and tenure.")
    st.markdown("**Not used**")
    st.caption("Age, gender, location, hire date, and the attrition outcome columns.")
    st.markdown("---")
    st.caption("Educational prototype | Fixed 80/20 stratified split | 5-fold stratified CV")


tab_overview, tab_assess, tab_evaluation, tab_explorer = st.tabs(
    ["Overview", "Interactive assessment", "Model evaluation", "Dataset explorer"]
)

with tab_overview:
    st.subheader("Workforce snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employee records", f"{profile['rows']:,}")
    c2.metric("Attrition cases", f"{profile['target_yes_count']:,}")
    c3.metric("Observed attrition rate", f"{profile['target_attrition_rate']:.1%}")
    c4.metric("Missing values", f"{profile['missing_cells_in_model_columns_and_target']:,}")

    left, right = st.columns([1, 1])
    with left:
        st.image(str(FIGURES / "01_target_distribution.png"), use_column_width=True)
    with right:
        st.image(str(FIGURES / "02_department_attrition.png"), use_column_width=True)

    st.subheader("What this project answers")
    st.markdown(
        """
        - **Business question:** Can the available HR metrics distinguish employees marked as attrited from those marked as retained?
        - **Outcome:** `Attrition_Flag` (1 = attrition, 0 = no attrition).
        - **Model comparison:** Logistic Regression, Random Forest, and a prior-only baseline.
        - **Model selection:** 5-fold stratified cross-validation average precision on the training split.
        - **Validation:** A separate 20% stratified hold-out set, not used for tuning.
        """
    )
    st.subheader("Observed group patterns - descriptive, not causal")
    d1, d2 = st.columns(2)
    with d1:
        dept = data.groupby("Department", dropna=False)["Attrition_Flag"].agg(Employees="count", Attrition_Cases="sum", Attrition_Rate="mean").reset_index()
        dept["Attrition_Rate"] = (dept["Attrition_Rate"] * 100).round(1)
        st.dataframe(dept.sort_values("Attrition_Rate", ascending=False), hide_index=True, use_column_width=True)
    with d2:
        emp = data.groupby("Employment_Type", dropna=False)["Attrition_Flag"].agg(Employees="count", Attrition_Cases="sum", Attrition_Rate="mean").reset_index()
        emp["Attrition_Rate"] = (emp["Attrition_Rate"] * 100).round(1)
        st.dataframe(emp.sort_values("Attrition_Rate", ascending=False), hide_index=True, use_column_width=True)
    st.caption("Small group sizes (particularly the 'Unknown' department) make subgroup rates unstable. They must not be interpreted as evidence of cause or used to target individuals.")

with tab_assess:
    st.subheader("Explore a hypothetical employee profile")
    st.write("Change the fields and submit to see how the saved model responds. Inputs should reflect a hypothetical or appropriately anonymized profile.")

    departments = sorted(data["Department"].dropna().astype(str).unique().tolist())
    roles = sorted(data["Job_Role"].dropna().astype(str).unique().tolist())
    employment_types = sorted(data["Employment_Type"].dropna().astype(str).unique().tolist())
    promotions = sorted(data["Promotion_Last_5_Years"].dropna().astype(str).unique().tolist())

    with st.form("employee_profile_form"):
        a, b, c = st.columns(3)
        with a:
            department = st.selectbox("Department", departments)
            role = st.selectbox("Job role", roles)
            employment_type = st.selectbox("Employment type", employment_types)
        with b:
            salary = st.number_input(
                "Annual salary (INR)",
                min_value=100000,
                max_value=3000000,
                value=int(data["Annual_Salary_INR"].median()),
                step=10000,
            )
            performance = st.select_slider("Performance rating", options=[1, 2, 3, 4, 5], value=3)
            attendance = st.slider("Attendance (%)", min_value=60.0, max_value=100.0, value=float(data["Attendance_Percentage"].median()), step=0.1)
        with c:
            training = st.slider("Training hours", min_value=0, max_value=100, value=int(data["Training_Hours"].median()), step=1)
            promotion = st.selectbox("Promotion in last five years?", promotions)
            tenure = st.slider("Tenure (years)", min_value=0.0, max_value=20.0, value=float(data["Tenure_Years"].median()), step=0.1)
        threshold = st.slider("Display threshold (exploratory only)", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
        submitted = st.form_submit_button("Run model assessment", type="primary", use_column_width=True)

    if submitted:
        row = pd.DataFrame(
            [{
                "Department": department,
                "Job_Role": role,
                "Employment_Type": employment_type,
                "Annual_Salary_INR": salary,
                "Performance_Rating": performance,
                "Attendance_Percentage": attendance,
                "Training_Hours": training,
                "Promotion_Last_5_Years": promotion,
                "Tenure_Years": tenure,
            }],
            columns=FEATURES,
        )
        score = float(model.predict_proba(row)[0, 1])
        above_threshold = score >= threshold
        st.markdown("---")
        st.subheader("Model output")
        x1, x2, x3 = st.columns(3)
        x1.metric("Model score", f"{score:.1%}")
        x2.metric("Selected display threshold", f"{threshold:.0%}")
        x3.metric("Output", "Above threshold" if above_threshold else "Below threshold")
        st.progress(min(max(score, 0.0), 1.0))
        st.warning(
            "This score is an uncalibrated model output, not a verified probability that the person will resign. "
            "The hold-out evaluation was weak; the threshold is only a visual control. Do not treat the result as an employee risk label or an action recommendation."
        )

    st.markdown("---")
    st.subheader("Batch scoring (CSV)")
    st.write("Upload a CSV containing all nine model input columns. The app will return an exploratory score per row; no employee identifier is required.")
    uploaded = st.file_uploader("Upload employee feature CSV", type=["csv"], key="batch_upload")
    batch_threshold = st.slider("Batch display threshold", 0.05, 0.95, 0.50, 0.05, key="batch_threshold")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            missing = [c for c in FEATURES if c not in batch.columns]
            if missing:
                st.error(f"Missing required model columns: {', '.join(missing)}")
            elif len(batch) == 0:
                st.warning("The uploaded CSV has no rows.")
            else:
                batch_features = batch[FEATURES].copy()
                batch_scores = model.predict_proba(batch_features)[:, 1]
                result = pd.DataFrame(
                    {
                        "Row_Number": range(1, len(batch) + 1),
                        "Exploratory_Model_Score": batch_scores,
                        "Above_Selected_Display_Threshold": batch_scores >= batch_threshold,
                    }
                )
                st.dataframe(result.head(30), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download scored CSV",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="hr_attrition_exploratory_scores.csv",
                    mime="text/csv",
                )
                st.warning("Batch scores are not suitable for workforce decisions. Use only for demonstrating the model pipeline.")
        except Exception as exc:
            st.error(f"Could not score the uploaded file: {exc}")

with tab_evaluation:
    st.subheader("Held-out model evaluation")
    st.write(f"Selected on training cross-validation: **{selected_name}**. Test split: {profile['test_rows']} records, including {profile['test_attrition_count']} attrition cases.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test ROC-AUC", f"{selected_metrics['test_roc_auc']:.3f}")
    m2.metric("Test average precision", f"{selected_metrics['test_average_precision']:.3f}")
    m3.metric("Test prevalence", f"{profile['target_prevalence_in_test']:.3f}")
    m4.metric("F1 at 0.50", f"{selected_metrics['test_f1_at_0_5']:.3f}")
    st.error("The selected model does not show useful hold-out discrimination. The test ROC-AUC is below 0.50 and the test average precision is below the positive-class prevalence. This prototype is not fit for operational use.")

    e1, e2 = st.columns(2)
    with e1:
        st.image(str(FIGURES / "03_roc_curves.png"), use_column_width=True)
        st.image(str(FIGURES / "05_confusion_matrix.png"), use_column_width=True)
    with e2:
        st.image(str(FIGURES / "04_precision_recall.png"), use_column_width=True)
        st.image(str(FIGURES / "06_score_distribution.png"), use_column_width=True)

    comparison_rows = []
    for name, values in comparison.items():
        comparison_rows.append(
            {
                "Model": name,
                "CV ROC-AUC (mean)": values["cv_roc_auc_mean"],
                "CV AP (mean)": values["cv_average_precision_mean"],
                "Test ROC-AUC": values["test_roc_auc"],
                "Test AP": values["test_average_precision"],
                "Test accuracy @ 0.50": values["test_accuracy_at_0_5"],
                "Test recall @ 0.50": values["test_recall_at_0_5"],
                "Test F1 @ 0.50": values["test_f1_at_0_5"],
            }
        )
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame(comparison_rows).round(3), use_container_width=True, hide_index=True)
    st.caption("Average precision (AP) is particularly informative for an imbalanced target. The dummy baseline has ROC-AUC 0.50 because it assigns the same score to every row; it does not identify attrition cases.")

with tab_explorer:
    st.subheader("Filter and inspect the anonymized dataset")
    selected_departments = st.multiselect(
        "Department filter",
        sorted(data["Department"].dropna().unique().tolist()),
        default=sorted(data["Department"].dropna().unique().tolist()),
    )
    selected_employment = st.multiselect(
        "Employment type filter",
        sorted(data["Employment_Type"].dropna().unique().tolist()),
        default=sorted(data["Employment_Type"].dropna().unique().tolist()),
    )
    filtered = data[data["Department"].isin(selected_departments) & data["Employment_Type"].isin(selected_employment)].copy()
    q1, q2, q3 = st.columns(3)
    q1.metric("Filtered records", f"{len(filtered):,}")
    q2.metric("Attrition cases", f"{int(filtered['Attrition_Flag'].sum()):,}")
    q3.metric("Observed attrition", f"{filtered['Attrition_Flag'].mean():.1%}" if len(filtered) else "-")
    st.dataframe(filtered.drop(columns=["Attrition_Status", "Attrition_Flag"], errors="ignore"), use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered anonymized data",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="hr_filtered_anonymized_data.csv",
        mime="text/csv",
    )
    st.caption("The source data contains no names, email addresses, or employee IDs. Keep it anonymized when using the app.")

st.markdown("---")
st.caption("Week 4 HR Analytics | Model prototype and report are educational deliverables. Historical associations are not evidence of causation or a reliable forecast of future resignations.")
