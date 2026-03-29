import streamlit as st 
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error,r2_score
st.title(" Student Performance Prediction (Lasso Regression)")
df=pd.read_csv("student_exam_scores.csv")
st.subheader("Data set Preview")
st.write(df.head())
features=['hours_studied','attendance_percent','sleep_hours','previous_scores']
target='exam_score'
X=df[features]
y=df[target]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)
model=Lasso(alpha=0.1)
model.fit(X_train_scaled,y_train)
y_pred=model.predict(X_test_scaled)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
st.subheader("Model Performance")
st.write("Mean Squared Error:",mse)
st.write("R2 Score:",r2)
st.subheader("Feature Importance")
coeff_df=pd.DataFrame({'Feature':features,'Coefficient':model.coef_})
st.write(coeff_df)
st.subheader("Insights")
for feature,coef in zip(features,model.coef_):
     if coef == 0:
        st.write(f"{feature} is not important")
     elif coef > 0:
        st.write(f" {feature} positively impacts score")
     else:
        st.write(f"{feature} negatively impacts score")
st.subheader("Predict Final score")
hours = st.slider("Hours Studied", 0.0, 12.0, 4.0)
attendance = st.slider("Attendance (%)", 0, 100, 75)
sleep = st.slider("Sleep Hours", 0.0, 12.0, 7.0)
prev_score = st.slider("Previous Scores", 0, 100, 60)
if st.button("Predict"):
    input_data=pd.DataFrame([[hours,attendance,sleep,prev_score]],columns=features)
    input_scaled=scaler.transform(input_data)
    prediction=model.predict(input_scaled)[0]
    prediction = max(0, min(60, prediction))
    st.success(f"Predicted Final Score(out of 60): {prediction:.2f}")

