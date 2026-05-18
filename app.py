import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("📊 Customer Churn Prediction - Logistic Regression")

# Load and prepare data
@st.cache_resource
def load_and_train_model():
    data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    
    # Store original data for visualization
    original_data = data.copy()
    
    # Encoding categorical variables
    categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
    if 'Churn' in categorical_cols:
        categorical_cols.remove('Churn')
    if 'customerID' in categorical_cols:
        categorical_cols.remove('customerID')
    
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        le_dict[col] = le
    
    # Encode target
    le_churn = LabelEncoder()
    data['Churn'] = le_churn.fit_transform(data['Churn'])
    
    # Drop unnecessary columns
    data = data.drop('customerID', axis=1, errors='ignore')
    
    # Feature scaling
    numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    numerical_cols.remove('Churn')
    
    scaler = StandardScaler()
    data[numerical_cols] = scaler.fit_transform(data[numerical_cols])
    
    # Separate independent and dependent variables
    X = data.drop('Churn', axis=1)
    y = data['Churn']
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train logistic regression model
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    
    return model, scaler, le_dict, X, accuracy, precision, recall, f1, conf_matrix, class_report, original_data

model, scaler, le_dict, X, accuracy, precision, recall, f1, conf_matrix, class_report, original_data = load_and_train_model()

# Display model performance
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Accuracy", f"{accuracy:.2%}")
with col2:
    st.metric("Precision", f"{precision:.2%}")
with col3:
    st.metric("Recall", f"{recall:.2%}")
with col4:
    st.metric("F1-Score", f"{f1:.2%}")

# Create tabs
tab1, tab2, tab3 = st.tabs(["🎯 Make Prediction", "📊 Model Performance", "📈 Dataset Analysis"])

with tab1:
    st.subheader("Enter Customer Information")
    
    # Create input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Demographics")
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"], key="senior")
        gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
        partner = st.selectbox("Has Partner", ["No", "Yes"], key="partner")
        dependents = st.selectbox("Has Dependents", ["No", "Yes"], key="dependents")
        
    with col2:
        st.write("### Services")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["No", "Yes"], key="phone")
        internet_service = st.selectbox("Internet Service Type", ["DSL", "Fiber optic", "No"], key="internet")
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], key="security")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.write("### Additional Services")
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], key="backup")
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], key="protection")
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], key="tech")
        
    with col4:
        st.write("### Contract & Billing")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], key="contract")
        paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"], key="paperless")
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)
    
    # Prepare input data
    if st.button("🔮 Predict Churn", key="predict"):
        input_data = {
            'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
            'gender': 1 if gender == "Male" else 0,
            'Partner': 1 if partner == "Yes" else 0,
            'Dependents': 1 if dependents == "Yes" else 0,
            'tenure': tenure,
            'PhoneService': 1 if phone_service == "Yes" else 0,
            'InternetService': le_dict['InternetService'].transform([internet_service])[0] if 'InternetService' in le_dict else 0,
            'OnlineSecurity': le_dict['OnlineSecurity'].transform([online_security])[0] if 'OnlineSecurity' in le_dict else 0,
            'OnlineBackup': le_dict['OnlineBackup'].transform([online_backup])[0] if 'OnlineBackup' in le_dict else 0,
            'DeviceProtection': le_dict['DeviceProtection'].transform([device_protection])[0] if 'DeviceProtection' in le_dict else 0,
            'TechSupport': le_dict['TechSupport'].transform([tech_support])[0] if 'TechSupport' in le_dict else 0,
            'Contract': le_dict['Contract'].transform([contract])[0] if 'Contract' in le_dict else 0,
            'PaperlessBilling': 1 if paperless_billing == "Yes" else 0,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }
        
        # Create dataframe with correct order
        input_df = pd.DataFrame([input_data])
        input_df = input_df[X.columns]
        
        # Scale input
        input_scaled = scaler.transform(input_df)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        st.markdown("---")
        st.subheader("📋 Prediction Result")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ Customer Likely to CHURN")
            else:
                st.success("✅ Customer Likely to STAY")
        
        with col2:
            st.metric("Churn Probability", f"{probability[1]:.2%}")
        
        with col3:
            st.metric("Retention Probability", f"{probability[0]:.2%}")

with tab2:
    st.subheader("Model Performance Metrics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
    
    with col2:
        st.write("### Classification Report")
        st.text(class_report)

with tab3:
    st.subheader("Dataset Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Customers", len(original_data))
    with col2:
        churn_count = (original_data['Churn'] == 'Yes').sum()
        churn_rate = (churn_count / len(original_data)) * 100
        st.metric("Churn Rate", f"{churn_rate:.2f}%")
    with col3:
        st.metric("Churned Customers", churn_count)
    
    st.write("### Churn Distribution")
    fig, ax = plt.subplots()
    original_data['Churn'].value_counts().plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
    ax.set_title('Customer Churn Distribution')
    ax.set_ylabel('Count')
    ax.set_xlabel('Churn')
    st.pyplot(fig)
    
    st.write("### Dataset Sample")
    st.dataframe(original_data.head(10))
