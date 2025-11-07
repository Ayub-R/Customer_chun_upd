import streamlit as st
import pandas as pd
import numpy as np

# Try to import required packages with error handling
try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
except ImportError as e:
    st.error(f"Missing required packages: {e}")
    st.stop()

# Set up the page
st.set_page_config(
    page_title="Bank Churn Predictor", 
    page_icon="🏦", 
    layout="wide"
)

# Title and description
st.title("🏦 Banking Customer Churn Prediction")
st.markdown("Predict which customers are at risk of leaving and take proactive action!")

# Load the model with better error handling
@st.cache_resource
def load_model():
    try:
        assets = joblib.load('churn_prediction_model.pkl')
        st.success("Model loaded successfully!")
        return assets
    except FileNotFoundError:
        st.error("Model file not found! Please upload churn_prediction_model.pkl")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load model
assets = load_model()
if assets is None:
    st.stop()

model = assets['model']
feature_columns = assets['feature_columns']

# Sidebar for customer input
st.sidebar.header("Customer Information")

# Input fields
st.sidebar.subheader("Demographics")
age = st.sidebar.slider("Age", 18, 100, 40)
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
geography = st.sidebar.selectbox("Country", ["France", "Germany", "Spain"])

st.sidebar.subheader("Financial Profile")
credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
balance = st.sidebar.number_input("Account Balance", 0, 300000, 50000)
estimated_salary = st.sidebar.number_input("Estimated Salary", 0, 250000, 75000)

st.sidebar.subheader("Banking Relationship")
tenure = st.sidebar.slider("Tenure (Years)", 0, 10, 3)
num_products = st.sidebar.slider("Number of Products", 1, 4, 1)
has_credit_card = st.sidebar.checkbox("Has Credit Card", value=True)
is_active_member = st.sidebar.checkbox("Is Active Member", value=True)

# Risk category function
def get_risk_category(prob):
    if prob >= 0.7:
        return "Extreme Risk"
    elif prob >= 0.5:
        return "High Risk" 
    elif prob >= 0.3:
        return "Medium Risk"
    else:
        return "Low Risk"

# Prediction function
def predict_churn():
    try:
        # Encode categorical variables
        gender_encoded = 0 if gender == "Female" else 1
        geography_encoded = 0 if geography == "France" else 1 if geography == "Germany" else 2
        
        # Create engineered features
        high_risk_3_plus_products = 1 if num_products >= 3 else 0
        medium_risk_1_product = 1 if num_products == 1 else 0
        safe_2_products = 1 if num_products == 2 else 0
        high_risk_germany = 1 if geography == "Germany" else 0
        high_risk_female = 1 if gender == "Female" else 0
        extreme_risk_german_female = 1 if (geography == "Germany" and gender == "Female") else 0
        low_activity_risk = 1 if not is_active_member else 0
        low_credit_score = 1 if credit_score < 580 else 0
        excellent_credit = 1 if credit_score >= 800 else 0
        zero_balance = 1 if balance == 0 else 0
        high_balance = 1 if balance > 100000 else 0
        
        # Create feature vector
        features = pd.DataFrame([{
            'CreditScore': credit_score,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_products,
            'HasCrCard': 1 if has_credit_card else 0,
            'IsActiveMember': 1 if is_active_member else 0,
            'EstimatedSalary': estimated_salary,
            'HighRisk_3PlusProducts': high_risk_3_plus_products,
            'MediumRisk_1Product': medium_risk_1_product,
            'Safe_2Products': safe_2_products,
            'HighRisk_Germany': high_risk_germany,
            'MediumRisk_Spain': 0,
            'HighRisk_Female': high_risk_female,
            'HighRisk_Senior': 0,
            'ExtremeRisk_GermanFemale': extreme_risk_german_female,
            'LowActivity_Risk': low_activity_risk,
            'LowCreditScore': low_credit_score,
            'ExcellentCredit': excellent_credit,
            'ZeroBalance': zero_balance,
            'HighBalance': high_balance,
            'Geography_encoded': geography_encoded,
            'Gender_encoded': gender_encoded
        }])
        
        # Ensure correct column order
        features = features[feature_columns]
        
        # Predict
        probability = model.predict_proba(features)[0, 1]
        risk_category = get_risk_category(probability)
        
        return probability, risk_category, features
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None, None

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Churn Risk Prediction")
    
    if st.button("Predict Churn Risk", type="primary"):
        with st.spinner("Analyzing..."):
            result = predict_churn()
            
        if result[0] is not None:
            probability, risk_category, features = result
            
            # Display results
            col1a, col1b = st.columns(2)
            with col1a:
                st.metric("Churn Probability", f"{probability:.1%}")
            with col1b:
                st.metric("Risk Category", risk_category)
            
            # Risk explanation
            st.subheader("Risk Assessment")
            if probability >= 0.7:
                st.error("Immediate Action Required - High risk of churn")
            elif probability >= 0.5:
                st.warning("High Risk - Proactive measures needed")
            elif probability >= 0.3:
                st.info("Medium Risk - Monitor closely")
            else:
                st.success("Low Risk - Standard monitoring")
            
            # Key risk factors
            st.subheader("Key Risk Drivers")
            risk_factors = []
            if features.iloc[0]['HighRisk_Germany'] == 1:
                risk_factors.append("German customer")
            if features.iloc[0]['HighRisk_Female'] == 1:
                risk_factors.append("Female customer")
            if features.iloc[0]['HighRisk_3PlusProducts'] == 1:
                risk_factors.append("3+ products")
            if features.iloc[0]['LowActivity_Risk'] == 1:
                risk_factors.append("Inactive member")
                
            for factor in risk_factors:
                st.write(f"• {factor}")

with col2:
    st.subheader("Model Performance")
    st.metric("Accuracy", "85.7%")
    st.metric("Precision", "73.2%")
    st.metric("Recall", "46.9%")
    st.metric("F1-Score", "57.2%")
    
    st.subheader("High-Risk Segments")
    st.write("• German Customers")
    st.write("• Female Customers")
    st.write("• 3+ Product Holders")
    st.write("• Inactive Members")

st.markdown("---")
st.markdown("Built with Streamlit and Machine Learning")
