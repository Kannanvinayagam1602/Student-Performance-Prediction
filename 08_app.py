
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0E1525;
    color: #F1F5F9;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Paragraph text */
p, label {
    color: #CBD5E1;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #192438;
    border: 1px solid #293A55;
    padding: 20px;
    border-radius: 12px;
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #60A5FA;
    font-weight: 700;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background-color: #192438;
    padding: 10px;
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    color: #CBD5E1;
    border-radius: 8px;
    padding: 10px 18px;
}

.stTabs [aria-selected="true"] {
    background-color: #2563EB !important;
    color: white !important;
}

/* Buttons */
.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

/* Input fields */
.stTextInput input,
.stNumberInput input {
    background-color: #192438;
    color: white;
    border-radius: 8px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111C30;
    border-right: 1px solid #293A55;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #293A55;
    border-radius: 10px;
}

/* Info boxes */
.stAlert {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #293A55;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODELS
# ==========================================

@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/02_student_performance.csv")


@st.cache_resource
def load_models():

    regression = joblib.load(
        "models/linear_regression_regressor.pkl"
    )

    classification = joblib.load(
        "models/logistic_regression.pkl"
    )

    return regression, classification


df = load_dataset()
regression_model, classification_model = load_models()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🎓 Student Analytics")

    st.caption("Academic Performance Prediction")

    st.divider()

    st.markdown("### Project Information")

    st.write("**Domain:** Machine Learning")

    st.write("**Regression:** Linear Regression")

    st.write("**Classification:** Logistic Regression")

    st.divider()

    st.markdown("### Dataset Information")

    st.metric("Total Records", len(df))

    st.metric(
        "Input Features",
        5
    )

    st.divider()

    st.caption(
        "Student Academic Performance and "
        "Risk Prediction System"
    )

    st.caption("Developed using Python & Streamlit")


# ==========================================
# HEADER
# ==========================================

st.title("🎓 Student Academic Performance Analytics")

st.markdown(
    """
    Monitor academic performance, analyse student data
    and identify students who may benefit from academic support.
    """
)

st.divider()


# ==========================================
# NAVIGATION TABS
# ==========================================

overview_tab, prediction_tab, performance_tab = st.tabs([
    "📊 Overview",
    "🔍 Student Prediction",
    "📈 Model Performance"
])


# ==========================================
# TAB 1 - OVERVIEW
# ==========================================

with overview_tab:

    st.header("Academic Performance Overview")

    st.caption(
        "Overall statistics based on the available student dataset."
    )

    total_students = len(df)

    average_score = df["final_score"].mean()

    support_count = int(
        (df["needs_support"] == 1).sum()
    )

    no_support_count = int(
        (df["needs_support"] == 0).sum()
    )

    support_percentage = (
        support_count / total_students
    ) * 100

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "👥 Total Students",
            f"{total_students:,}"
        )

    with col2:
        st.metric(
            "📚 Average Score",
            f"{average_score:.2f} / 100"
        )

    with col3:
        st.metric(
            "⚠️ Support Flagged",
            f"{support_count:,}"
        )

    with col4:
        st.metric(
            "📊 Support Percentage",
            f"{support_percentage:.2f}%"
        )

    st.divider()

    # SUPPORT DISTRIBUTION

    st.subheader("Student Support Distribution")

    support_data = pd.DataFrame({
        "Category": [
            "No Support Flag",
            "Support Flag"
        ],
        "Students": [
            no_support_count,
            support_count
        ]
    })

    col1, col2 = st.columns([1.5, 1])

    with col1:

        st.markdown("#### Student Distribution Chart")

        st.bar_chart(
            support_data.set_index("Category"),
            color="#3B82F6"
        )

    with col2:

        st.markdown("#### Distribution Details")

        st.dataframe(
            support_data,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Students with Support Flag",
            f"{support_percentage:.2f}%"
        )

    st.divider()

    # FINAL SCORE DISTRIBUTION

    st.subheader("Final Score Distribution")

    score_bins = pd.cut(
        df["final_score"],
        bins=[0, 40, 50, 60, 70, 80, 90, 100],
        include_lowest=True
    )

    score_distribution = (
        score_bins.value_counts()
        .sort_index()
        .reset_index()
    )

    score_distribution.columns = [
        "Score Range",
        "Students"
    ]

    score_distribution["Score Range"] = (
        score_distribution["Score Range"].astype(str)
    )

    st.bar_chart(
        score_distribution.set_index("Score Range"),
        color="#22C55E"
    )

    st.divider()

    # DATASET PREVIEW

    st.subheader("Student Dataset Preview")

    st.caption("First 10 records from the dataset.")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Support counts represent the existing dataset labels, "
        "not new model predictions."
    )


# ==========================================
# TAB 2 - STUDENT PREDICTION
# ==========================================

with prediction_tab:

    st.header("Individual Student Prediction")

    st.caption(
        "Enter academic details to estimate the student's "
        "final score and support indicator."
    )

    st.divider()

    # INPUT SECTION

    st.subheader("📝 Student Information")

    col1, col2 = st.columns(2)

    with col1:

        student_id = st.text_input(
            "Anonymised Student ID",
            placeholder="Example: STU001"
        )

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        study_hours = st.number_input(
            "Study Hours Per Week",
            min_value=0.0,
            max_value=100.0,
            value=10.0
        )

    with col2:

        internal_marks = st.number_input(
            "Internal Marks (%)",
            min_value=0.0,
            max_value=100.0,
            value=65.0
        )

        assignment = st.number_input(
            "Assignment Completion (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0
        )

        previous_grade = st.number_input(
            "Previous Grade (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

    st.divider()

    # PREDICTION BUTTON

    if st.button(
        "🚀 Predict Student Performance",
        type="primary"
    ):

        student = pd.DataFrame([{
            "attendance_pct": attendance,
            "study_hours_week": study_hours,
            "internal_marks_pct": internal_marks,
            "assignment_completion_pct": assignment,
            "previous_grade_pct": previous_grade
        }])

        predicted_score = regression_model.predict(
            student
        )[0]

        support_prediction = classification_model.predict(
            student
        )[0]

        st.divider()

        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Final Score",
                f"{predicted_score:.2f} / 100"
            )

        with col2:

            if support_prediction == 1:

                st.warning(
                    "⚠️ May Need Academic Support"
                )

            else:

                st.success(
                    "✅ No Support Flag Predicted"
                )

        st.divider()

        st.subheader("📋 Student Input Indicators")

        st.dataframe(
            student.T.rename(
                columns={0: "Value"}
            ),
            use_container_width=True
        )

        st.info(
            "This is a machine-learning-generated indicator. "
            "Faculty should review the student before deciding "
            "on any academic support action."
        )

        st.caption(
            "Student ID: " +
            (student_id if student_id else "Not provided")
        )


# ==========================================
# TAB 3 - MODEL PERFORMANCE
# ==========================================

with performance_tab:

    st.header("Machine Learning Model Performance")

    st.caption(
        "Comparison of trained regression and classification models."
    )

    # CLASSIFICATION

    st.subheader("🎯 Classification Models")

    classification_file = (
        "outputs/classification_comparison.csv"
    )

    if os.path.exists(classification_file):

        classification_results = pd.read_csv(
            classification_file
        )

        st.markdown("#### Classification Results")

        st.dataframe(
            classification_results,
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### F1 Score Comparison")

            st.bar_chart(
                classification_results.set_index("Model")[
                    ["F1 Score"]
                ],
                color="#3B82F6"
            )

        with col2:

            st.markdown("#### Recall Comparison")

            st.bar_chart(
                classification_results.set_index("Model")[
                    ["Recall"]
                ],
                color="#22C55E"
            )

    else:

        st.warning(
            "Classification comparison file not found."
        )

    st.divider()

    # REGRESSION

    st.subheader("📈 Regression Models")

    regression_file = (
        "outputs/regression_comparison.csv"
    )

    if os.path.exists(regression_file):

        regression_results = pd.read_csv(
            regression_file
        )

        st.markdown("#### Regression Results")

        st.dataframe(
            regression_results,
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### RMSE Comparison")

            st.bar_chart(
                regression_results.set_index("Model")[
                    ["RMSE"]
                ],
                color="#F59E0B"
            )

        with col2:

            st.markdown("#### R² Score Comparison")

            st.bar_chart(
                regression_results.set_index("Model")[
                    ["R2 Score"]
                ],
                color="#A78BFA"
            )

    else:

        st.warning(
            "Regression comparison file not found."
        )

    st.divider()

    st.info(
        "Model metrics are calculated using the existing test dataset. "
        "They do not guarantee future prediction performance."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94A3B8; padding:15px;">

    <b>Student Academic Performance and Risk Prediction</b><br>

    Developed using Python | Pandas | Scikit-learn | Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
