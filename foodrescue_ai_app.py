import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="FoodRescue AI", page_icon="🥕", layout="wide")

# Demo training data is synthetic. It demonstrates the workflow, not a validated food-safety model.
@st.cache_resource
def train_demo_model():
    rng = np.random.default_rng(17)
    n = 1800
    food_types = ["Cooked meal", "Vegetables", "Fruit", "Dairy", "Bread", "Packaged food"]
    perishability = {"Cooked meal": 3.0, "Vegetables": 2.0, "Fruit": 1.8,
                     "Dairy": 3.0, "Bread": 1.0, "Packaged food": 0.5}
    rows = []
    labels = []
    for _ in range(n):
        food = rng.choice(food_types)
        hours = rng.uniform(2, 120)
        temp = rng.uniform(2, 32)
        quantity = rng.uniform(0.5, 100)
        storage = rng.choice(["Refrigerated", "Room temperature", "Frozen"])
        temp_effect = max(0, temp - 5) / 12 if storage != "Frozen" else 0
        time_effect = hours / 48 * perishability[food]
        storage_effect = {"Refrigerated": 0, "Room temperature": 1.2, "Frozen": -1.2}[storage]
        score = time_effect + temp_effect + storage_effect + rng.normal(0, 0.7)
        rows.append([food, hours, temp, quantity, storage])
        labels.append("High" if score > 4.1 else ("Medium" if score > 2.0 else "Low"))
    df = pd.DataFrame(rows, columns=["food_type", "hours", "temperature", "quantity", "storage"])
    y = np.array(labels)
    categorical = ["food_type", "storage"]
    numeric = ["hours", "temperature", "quantity"]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", Pipeline([("imputer", SimpleImputer()), ("scale", StandardScaler())]), numeric)
    ])
    model = Pipeline([("prep", pre), ("clf", RandomForestClassifier(
        n_estimators=160, max_depth=10, random_state=17, class_weight="balanced"
    ))])
    model.fit(df, y)
    return model

model = train_demo_model()

st.title("🥕 FoodRescue AI")
st.subheader("Turn surplus food into timely community support")
st.markdown(
    "An SDG 12 prototype that estimates **redistribution urgency** for surplus food "
    "and suggests a practical next action. It can also support SDG 2 (Zero Hunger)."
)

with st.sidebar:
    st.header("About this prototype")
    st.write("**SDGs:** 12 – Responsible Consumption and Production; 2 – Zero Hunger")
    st.write("**Users:** restaurants, grocery stores, campus cafeterias and food banks")
    st.caption("Demo model trained on synthetic data. Predictions are illustrative, not food-safety advice.")

left, right = st.columns([1, 1])
with left:
    st.header("1. Enter surplus food details")
    food_type = st.selectbox("Food category", ["Cooked meal", "Vegetables", "Fruit", "Dairy", "Bread", "Packaged food"])
    quantity = st.number_input("Available quantity (kg)", min_value=0.1, max_value=500.0, value=8.0, step=0.5)
    hours = st.slider("Hours until use-by / quality deadline", 2, 120, 24)
    storage = st.selectbox("Storage condition", ["Refrigerated", "Room temperature", "Frozen"])
    temperature = st.slider("Current storage temperature (°C)", 0, 35, 5)
    submitted = st.button("Assess redistribution urgency", type="primary", use_container_width=True)

with right:
    st.header("2. AI recommendation")
    if submitted:
        sample = pd.DataFrame([{
            "food_type": food_type,
            "hours": hours,
            "temperature": temperature,
            "quantity": quantity,
            "storage": storage
        }])
        probabilities = model.predict_proba(sample)[0]
        classes = model.classes_
        urgency = classes[int(np.argmax(probabilities))]
        confidence = float(np.max(probabilities))
        if urgency == "High":
            action = "Contact a nearby food bank or verified NGO immediately. Arrange same-day collection."
            color = "🔴"
            window = "Act now"
        elif urgency == "Medium":
            action = "Create a pickup listing and contact community kitchens. Aim to redistribute today."
            color = "🟠"
            window = "Within the day"
        else:
            action = "List the food for planned redistribution and keep it stored appropriately."
            color = "🟢"
            window = "Plan a timely pickup"

        st.metric("Predicted urgency", f"{color} {urgency}")
        st.progress(confidence, text=f"Demo model confidence: {confidence:.0%}")
        st.info(action)
        st.write(f"**Suggested response:** {window}")
        st.write(f"**Potential servings:** approximately {max(1, int(quantity / 0.35))} (assuming 350 g per serving).")
        st.caption("Always verify packaging, handling history, allergen information and local food-safety requirements before donation.")
    else:
        st.info("Enter the food details and select **Assess redistribution urgency** to see a recommendation.")

st.divider()
st.header("3. Example community pickup board")
board = pd.DataFrame([
    ["Cafe near campus", "Cooked meal", 12, "High", "Pickup needed today"],
    ["Green Basket Store", "Vegetables", 18, "Medium", "Pickup by evening"],
    ["Community bakery", "Bread", 6, "Low", "Schedule pickup"],
], columns=["Donor", "Food", "Quantity (kg)", "AI urgency", "Suggested action"])
st.dataframe(board, use_container_width=True, hide_index=True)

st.header("4. How the solution works")
st.markdown("""
1. **Input:** a donor enters food category, quantity, storage condition, temperature and time remaining.
2. **AI prediction:** a Random Forest model estimates low, medium or high redistribution urgency.
3. **Action:** the app recommends a pickup timeframe and a suitable redistribution action.
4. **Impact tracking:** the pickup board can be extended to record confirmed donations, meals served and food diverted from waste.
""")

st.caption("Prototype limitation: the model is trained on generated example data only. A real deployment needs locally collected, expert-reviewed data, food-safety controls, verified recipient organisations, and privacy safeguards.")
