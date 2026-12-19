import streamlit as st
import joblib

# 1. Load the saved vectorizer and model
@st.cache_resource
def load_assets():
    vectorizer = joblib.load("tfidf_bigram.pkl")
    model = joblib.load("sentiment_model.pkl")
    return vectorizer, model

vectorizer, model = load_assets()

# 2. App Title & Description
st.title("🛍️ Product Review Sentiment Analyzer")
st.write("Enter a customer product review below to predict whether the sentiment is **Positive** or **Negative**.")

# 3. Text Input Box
user_review = st.text_area(
    "Customer Review:",
    placeholder="e.g., The battery died after two days and customer support was no help...",
    height=120
)

# 4. Predict Button
if st.button("Analyze Sentiment"):
    if user_review.strip() == "":
        st.warning("Please type a review first!")
    else:
        # Transform text and predict
        vec_text = vectorizer.transform([user_review])
        prediction = model.predict(vec_text)[0]
        probabilities = model.predict_proba(vec_text)[0]
        confidence = max(probabilities) * 100

        # Display Result
        if prediction == "Positive":
            st.success(f"**Predicted Sentiment: Positive** ({confidence:.1f}% confidence)")
        else:
            st.error(f"**Predicted Sentiment: Negative** ({confidence:.1f}% confidence)")