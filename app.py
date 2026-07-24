import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Mental Health Score Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD MODEL ---------------- #
@st.cache_resource
def load_model():
    return joblib.load("Mental_Health_Model.pkl")

model = load_model()

# ---------------- TOP COUNTRIES ---------------- #
top_countries = [
    "Other",
    "India",
    "USA",
    "Canada",
    "Australia",
    "UK",
    "Germany",
    "Mexico",
    "Turkey",
    "France"
]

# ---------------- CUSTOM CSS ---------------- #
def load_css():
    with open("assets/style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()
# ---------------- HERO ---------------- #

st.markdown("""

<div class='hero'>

<h1>🧠 Mental Health Signal</h1>

<p>

Estimate a student's Mental Health Score using
their lifestyle, academic habits, digital behaviour
and stress indicators.

</p>

</div>

""", unsafe_allow_html=True)

# ---------------- SIDEBAR ---------------- #

st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/3135/3135715.png",
    width=120
)

st.sidebar.title("Mental Health Score")

st.sidebar.info(
"""
This application predicts a student's
Mental Health Score using a Machine
Learning model.

Model:
Regression

Framework:
Streamlit

Author:
Nandini Borse
"""
)

st.sidebar.success("Ready for Prediction ✅")

# ==========================================================
#                  USER INPUT SECTION
# ==========================================================

st.markdown("## 📋 Student Information")

col1, col2 = st.columns(2)

# ===========================
# Left Column
# ===========================

with col1:

    st.markdown("### 👤 Profile")

    age = st.number_input(
        "Age",
        min_value=10,
        max_value=100,
        value=20
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    country = st.selectbox(
        "Country",
        [
            "India",
            "USA",
            "Canada",
            "Australia",
            "UK",
            "Germany",
            "Mexico",
            "Turkey",
            "France",
            "Brazil",
            "Japan",
            "China",
            "Italy",
            "Spain",
            "Russia",
            "Other"
        ]
    )

    academic_level = st.selectbox(
        "Academic Level",
        [
            "High School",
            "Undergraduate",
            "Graduate"
        ]
    )

    most_used_platform = st.selectbox(
        "Most Used Platform",
        [
            "Instagram",
            "YouTube",
            "Facebook",
            "Twitter",
            "LinkedIn",
            "WhatsApp",
            "Snapchat",
            "TikTok",
            "LINE",
            "WeChat",
            "KakaoTalk",
            "VKontakte"
        ]
    )

# ===========================
# Right Column
# ===========================

with col2:

    st.markdown("### 📚 Academic & Lifestyle")

    purpose_of_use = st.selectbox(
        "Purpose of Use",
        [
            "Education",
            "Entertainment",
            "Networking",
            "News"
        ]
    )

    avg_daily_usage_hours = st.slider(
        "Average Daily Usage (Hours)",
        0.0,
        24.0,
        5.0,
        0.5
    )

    daily_unlocks = st.slider(
        "Daily Unlocks",
        0,
        500,
        120
    )

    study_hours = st.slider(
        "Study Hours",
        0.0,
        15.0,
        5.0,
        0.5
    )

    physical_activity_hours = st.slider(
        "Physical Activity Hours",
        0.0,
        10.0,
        2.0,
        0.5
    )

    sleep_hours_per_night = st.slider(
        "Sleep Hours Per Night",
        0.0,
        12.0,
        7.0,
        0.5
    )

    stress_level = st.selectbox(
        "Stress Level",
        [
            "Low",
            "Medium",
            "High",
            "Very High"
        ]
    )

# ==========================================================
#                    PREDICTION BUTTON
# ==========================================================

st.markdown("---")

col_left, col_center, col_right = st.columns([1,2,1])

with col_center:
    predict = st.button("🚀 Predict Mental Health Score")


# ==========================================================
#                      PREDICTION
# ==========================================================

if predict:

    with st.spinner("Analyzing student behaviour..."):

        # Group Country
        country_group = country if country in top_countries else "Other"

        # Create DataFrame (same as training)
        input_df = pd.DataFrame([{

            "Age": age,
            "Gender": gender,
            "Country": country,
            "Academic_Level": academic_level,
            "Most_Used_Platform": most_used_platform,
            "Purpose_Of_Use": purpose_of_use,
            "Avg_Daily_Usage_Hours": avg_daily_usage_hours,
            "Daily_Unlocks": daily_unlocks,
            "Study_Hours": study_hours,
            "Physical_Activity_Hours": physical_activity_hours,
            "Sleep_Hours_Per_Night": sleep_hours_per_night,
            "Stress_Level": stress_level,
            "Grouped_Countries": country_group

        }])

        prediction = model.predict(input_df)[0]

        score = round(float(prediction),2)


    st.markdown("<br>",unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="prediction-card">

        <h2 style="color:white;">🧠 Predicted Mental Health Score</h2>

        <h1 style="color:#38BDF8;font-size:60px;">
        {score}
        </h1>

        </div>

        """,
        unsafe_allow_html=True
    )


    st.markdown("<br>", unsafe_allow_html=True)

    if score >= 8:

        st.success("🟢 Excellent Mental Health")

        st.info("""
The student demonstrates excellent mental well-being.

✔ Balanced lifestyle

✔ Healthy sleep

✔ Good academic routine

✔ Low stress
""")

    elif score >= 6:

        st.success("🟡 Good Mental Health")

        st.info("""
Mental health is generally good.

Maintain healthy habits.

Exercise regularly.

Avoid excessive screen time.
""")

    elif score >= 4:

        st.warning("🟠 Moderate Mental Health")

        st.warning("""
Stress levels are increasing.

Increase sleep duration.

Reduce social media usage.

Maintain physical activity.
""")

    else:

        st.error("🔴 Poor Mental Health")

        st.error("""
The student may be at risk.

Consider:

• Better sleep

• Regular exercise

• Less screen time

• Mental health support
""")

    st.markdown("---")

    st.subheader("📊 Mental Health Meter")

    percentage = max(0, min(score * 10, 100))

    st.progress(int(percentage))

    st.metric(
        "Mental Health Score",
        f"{score}/10"
    )