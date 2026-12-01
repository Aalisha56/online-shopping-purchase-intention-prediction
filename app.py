
import os
import joblib
import streamlit as st
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Shopper Purchase Intention", page_icon="🛍️", layout="wide")
st.title("🛍️ Online Shopping Purchase Intention")
st.write("An educational Machine Learning demonstration using a Decision Tree Classifier.")
st.caption("The prediction estimates a pattern learned from historical UCI data. It is not a guarantee that a visitor will purchase.")

MODEL_FILE = "decision_tree_purchase_model.joblib"

@st.cache_resource
def load_or_train_model():
    if os.path.exists(MODEL_FILE):
        return joblib.load(MODEL_FILE)
    data = fetch_ucirepo(id=468)
    X = data.data.features.copy()
    y = data.data.targets.iloc[:, 0].astype(bool).astype(int)
    cat = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    for c in cat:
        X[c] = X[c].astype(str)
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), cat),
        ("numeric", "passthrough", num)
    ])
    pipe = Pipeline([
        ("preprocessor", prep),
        ("classifier", DecisionTreeClassifier(
            criterion="gini", max_depth=6, min_samples_leaf=20,
            class_weight="balanced", random_state=42
        ))
    ])
    pipe.fit(X, y)
    joblib.dump(pipe, MODEL_FILE)
    return pipe

try:
    model = load_or_train_model()
except Exception as e:
    st.error("The model could not be loaded or trained. Check the internet connection and package installation.")
    st.exception(e)
    st.stop()

st.subheader("Enter a browsing session")
c1, c2, c3 = st.columns(3)
with c1:
    administrative = st.number_input("Administrative pages", 0, 50, 1)
    admin_duration = st.number_input("Time on administrative pages (seconds)", 0.0, 10000.0, 30.0)
    informational = st.number_input("Informational pages", 0, 50, 0)
    info_duration = st.number_input("Time on informational pages (seconds)", 0.0, 10000.0, 0.0)
    product_related = st.number_input("Product-related pages", 0, 200, 5)
    product_duration = st.number_input("Time on product pages (seconds)", 0.0, 50000.0, 300.0)
with c2:
    bounce = st.number_input("Bounce rate", 0.0, 1.0, 0.02, 0.01)
    exit_rate = st.number_input("Exit rate", 0.0, 1.0, 0.04, 0.01)
    page_values = st.number_input("Page values", 0.0, 5000.0, 0.0)
    special_day = st.number_input("Special day proximity", 0.0, 1.0, 0.0, 0.1)
    month = st.selectbox("Month", ["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"])
    visitor_type = st.selectbox("Visitor type", ["Returning_Visitor","New_Visitor","Other"])
with c3:
    operating_system = st.selectbox("Operating system code", list(range(1,9)), index=2)
    browser = st.selectbox("Browser code", list(range(1,14)), index=1)
    region = st.selectbox("Region code", list(range(1,10)), index=0)
    traffic_type = st.selectbox("Traffic type code", list(range(1,21)), index=1)
    weekend = st.selectbox("Weekend session?", [False, True])

if st.button("Predict purchase intention", type="primary"):
    row = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": admin_duration,
        "Informational": informational,
        "Informational_Duration": info_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_duration,
        "BounceRates": bounce,
        "ExitRates": exit_rate,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_system,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor_type,
        "Weekend": weekend
    }])
    row["Weekend"] = row["Weekend"].astype(str)

    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][1])
    if prediction == 1:
        st.success("Model prediction: Purchase-intention session")
    else:
        st.info("Model prediction: No-purchase session")
    st.metric("Estimated purchase probability", f"{probability:.1%}")
    st.progress(probability)
    st.caption("Probability is the model's estimated score for this input, not a certainty or a calibrated business forecast.")

with st.expander("About this project"):
    st.write("Dataset: UCI Online Shoppers Purchasing Intention Dataset (12,330 sessions). Algorithm: Decision Tree Classifier. The training pipeline uses one-hot encoding for categorical fields and class weighting to address class imbalance.")
    st.write("For academic demonstration only. Avoid entering personal or sensitive customer information.")
