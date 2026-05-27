# app.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

with open("models/random_forest_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/feature_columns.pkl", "rb") as file:
    feature_columns = pickle.load(file)

# ==========================================
# TITLE SECTION
# ==========================================

st.title("🏠 House Price Prediction")
st.write(
    "Predict house prices using a Random Forest Regressor model."
)

st.divider()

# ==========================================
# SIDEBAR INPUTS
# ==========================================

st.sidebar.header("Enter House Details")

area = st.sidebar.slider(
    "Area (sq ft)",
    500,
    20000,
    5000
)

bedrooms = st.sidebar.slider(
    "Bedrooms",
    1,
    10,
    3
)

bathrooms = st.sidebar.slider(
    "Bathrooms",
    1,
    10,
    2
)

stories = st.sidebar.slider(
    "Stories",
    1,
    5,
    2
)

parking = st.sidebar.slider(
    "Parking",
    0,
    5,
    1
)

mainroad = st.sidebar.selectbox(
    "Main Road",
    ["yes", "no"]
)

guestroom = st.sidebar.selectbox(
    "Guest Room",
    ["yes", "no"]
)

basement = st.sidebar.selectbox(
    "Basement",
    ["yes", "no"]
)

hotwaterheating = st.sidebar.selectbox(
    "Hot Water Heating",
    ["yes", "no"]
)

airconditioning = st.sidebar.selectbox(
    "Air Conditioning",
    ["yes", "no"]
)

prefarea = st.sidebar.selectbox(
    "Preferred Area",
    ["yes", "no"]
)

furnishingstatus = st.sidebar.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

# ==========================================
# PREPARE INPUT DATA
# ==========================================

input_dict = {
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "parking": parking,
    "mainroad_yes": 1 if mainroad == "yes" else 0,
    "guestroom_yes": 1 if guestroom == "yes" else 0,
    "basement_yes": 1 if basement == "yes" else 0,
    "hotwaterheating_yes": 1 if hotwaterheating == "yes" else 0,
    "airconditioning_yes": 1 if airconditioning == "yes" else 0,
    "prefarea_yes": 1 if prefarea == "yes" else 0,
    "furnishingstatus_semi-furnished":
        1 if furnishingstatus == "semi-furnished" else 0,
    "furnishingstatus_unfurnished":
        1 if furnishingstatus == "unfurnished" else 0
}

input_df = pd.DataFrame([input_dict])

# Add missing columns
for col in feature_columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Arrange columns properly
input_df = input_df[feature_columns]

# ==========================================
# MAIN CONTENT
# ==========================================

col1, col2 = st.columns([2, 1])

# ==========================================
# LEFT COLUMN
# ==========================================

with col1:

    st.subheader(" Input Summary")

    st.dataframe(input_df)

    if st.button("Predict Price"):

        prediction = model.predict(input_df)[0]

        st.success(
            f"Estimated House Price: ₹ {prediction:,.2f}"
        )

        # ==================================
        # HOUSE CATEGORY
        # ==================================

        if prediction < 3000000:
            st.info("Category: Budget House")

        elif prediction < 7000000:
            st.info("Category: Mid-Range House")

        else:
            st.info("Category: Luxury House")

        st.divider()

        # ==================================
        # FEATURE IMPORTANCE
        # ==================================

        st.subheader("📊 Feature Importance")

        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.barh(
            importance_df["Feature"],
            importance_df["Importance"]
        )

        ax.set_xlabel("Importance")
        ax.set_title("Top 10 Important Features")

        plt.gca().invert_yaxis()

        st.pyplot(fig)

# ==========================================
# RIGHT COLUMN
# ==========================================

with col2:

    st.subheader(" Model Information")

    st.metric(
        label="Algorithm",
        value="Random Forest"
    )

    st.metric(
        label="Model Type",
        value="Regression"
    )

    st.metric(
        label="Dataset",
        value="Housing Prices"
    )

    st.metric(
        label="Features",
        value=len(feature_columns)
    )

    st.divider()

    st.subheader(" Project Highlights")

    st.write("""
    ✔ Handles non-linear relationships
    
    ✔ Reduces overfitting
    
    ✔ Works with categorical features
    
    ✔ Provides feature importance
    
    ✔ High prediction accuracy
    """)