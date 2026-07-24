import joblib
import pandas as pd

# -----------------------------
# Load Trained Model
# -----------------------------
model = joblib.load("Mental_Health_Model.pkl")

# -----------------------------
# Top Countries
# -----------------------------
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


# -----------------------------
# Prediction Function
# -----------------------------
def predict_score(
    age,
    gender,
    country,
    academic_level,
    most_used_platform,
    purpose_of_use,
    avg_daily_usage_hours,
    daily_unlocks,
    study_hours,
    physical_activity_hours,
    sleep_hours_per_night,
    stress_level,
):
    """
    Predict Mental Health Score
    """

    # Group Country
    country_group = (
        country
        if country in top_countries
        else "Other"
    )

    # Create DataFrame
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
        "Grouped_country": country_group
    }])

    prediction = model.predict(input_df)[0]

    return round(float(prediction), 2)


# -----------------------------
# Interpretation Function
# -----------------------------
def get_status(score):

    if score >= 8:
        return (
            "🟢 Excellent",
            "The student demonstrates excellent mental well-being."
        )

    elif score >= 6:
        return (
            "🟡 Good",
            "Mental health is generally good. Maintain healthy habits."
        )

    elif score >= 4:
        return (
            "🟠 Moderate",
            "Stress levels are increasing. Consider improving lifestyle habits."
        )

    else:
        return (
            "🔴 Poor",
            "The student may be at risk. Consider professional guidance."
        )


# -----------------------------
# Recommendation Function
# -----------------------------
def get_recommendation(score):

    if score >= 8:
        return [
            "✅ Continue your current routine.",
            "💤 Maintain healthy sleep.",
            "🏃 Keep exercising.",
            "📚 Continue balanced study habits."
        ]

    elif score >= 6:
        return [
            "😴 Sleep at least 7–8 hours.",
            "🏃 Exercise regularly.",
            "📱 Reduce unnecessary screen time.",
            "🍎 Maintain a healthy diet."
        ]

    elif score >= 4:
        return [
            "📉 Reduce social media usage.",
            "🧘 Practice meditation.",
            "😴 Improve sleep schedule.",
            "🚶 Increase physical activity."
        ]

    else:
        return [
            "❤️ Seek support from family or friends.",
            "👨‍⚕️ Consult a mental health professional.",
            "📵 Reduce screen time significantly.",
            "💤 Improve sleep quality.",
            "🏃 Exercise daily."
        ]