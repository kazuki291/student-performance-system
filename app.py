import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="Student Prediction", layout="centered")

# -------------------------
# LOAD DATASET
# -------------------------
dataset = pd.read_csv("student_performance_data.csv")

# Create selected features
dataset['Test'] = dataset['final_exam_score']
dataset['Homework'] = dataset['assignment_score']
dataset['Punctuality'] = dataset['attendance_percentage']

# Create target label
dataset['Score'] = (
    dataset['Test'] * 0.40 +
    dataset['Homework'] * 0.35 +
    dataset['Punctuality'] * 0.25
)

def get_performance(score):
    if score >= 75:
        return "High Performance"
    elif score >= 50:
        return "Moderate Performance"
    else:
        return "Low Performance"

dataset['Result'] = dataset['Score'].apply(get_performance)

# Features and target
X = dataset[['Test', 'Homework', 'Punctuality']]
y = dataset['Result']

# -------------------------
# TRAIN MODEL
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

svm_model = SVC()
svm_model.fit(X_train, y_train)

accuracy = svm_model.score(X_test, y_test)

# -------------------------
# EXPLANATION FUNCTION
# -------------------------
def explain_prediction(exam, hw, att):
    reasons = []

    if exam >= 75:
        reasons.append("Strong exam performance")
    elif exam >= 50:
        reasons.append("Average exam performance")
    else:
        reasons.append("Weak exam performance")

    if hw >= 75:
        reasons.append("Strong homework performance")
    elif hw >= 50:
        reasons.append("Average homework performance")
    else:
        reasons.append("Weak homework performance")

    if att >= 75:
        reasons.append("Good attendance")
    elif att >= 50:
        reasons.append("Moderate attendance")
    else:
        reasons.append("Poor attendance")

    return reasons

# -------------------------
# USER INTERFACE
# -------------------------
st.title("🎓 Student Performance Prediction System")
st.subheader("An Intelligent Student Performance Prediction System for Educational Support")

st.write("Enter student values below:")

exam = st.slider("Test Score", 0, 100, 70)
hw = st.slider("Homework Score", 0, 100, 70)
att = st.slider("Attendance (%)", 0, 100, 70)

# -------------------------
# PREDICT BUTTON
# -------------------------
if st.button("Predict"):

    input_data = pd.DataFrame(
        [[exam, hw, att]],
        columns=['Test', 'Homework', 'Punctuality']
    )

    # Main SVM Prediction
    prediction = svm_model.predict(input_data)[0]

    score = (exam * 0.40) + (hw * 0.35) + (att * 0.25)

    # Extreme low case
    if exam == 0 and hw == 0 and att == 0:
        prediction = "Low Performance"

    elif score >= 75:
        prediction = "High Performance"

    elif score >= 40:
        prediction = "Moderate Performance"

    else:
        prediction = "Low Performance"

    # Show Result
    st.success(f"Prediction: {prediction}")

    # Explanation
    st.write("### Explanation")
    reasons = explain_prediction(exam, hw, att)

    for reason in reasons:
        st.write("- " + reason)

# -------------------------
# FOOTER
# -------------------------
st.write("---")
st.info(f"SVM Model Accuracy: {accuracy:.2%}")