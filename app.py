import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Emotion Detection System",
    page_icon="😊",
    layout="wide"
)
# LOAD MODEL & VECTORIZER


@st.cache_resource
def load_artifacts():

    model = joblib.load(
        "models/logistic_regression_model.pkl"
    )

    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_artifacts()

emotion_icons = {
    "neutral":"😐",
    "worry":"😟",
    "happiness":"😊",
    "sadness":"😢",
    "love":"❤️",
    "hate":"😡"
}

def predict_sentiment(text):

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)[0]

    probabilities = model.predict_proba(text_vector)[0]

    return prediction, probabilities


if "history" not in st.session_state:
    st.session_state.history=[]


st.title("😊 Emotion Detection System")

st.markdown("""
Detect emotions from text using
**TF-IDF + Logistic Regression**
""")

st.divider()

user_text = st.text_area(
    "Enter Your Text",
    height=180,
    placeholder="Example: I am feeling very happy today..."
)


if st.button("Predict Emotion"):

    if user_text.strip()=="":

        st.warning(
            "Please enter some text"
        )

    else:

        prediction, probabilities = predict_sentiment(
            user_text
        )

        st.session_state.history.append(
            [user_text,prediction]
        )

        col1,col2=st.columns(2)

        with col1:

            st.subheader("Input Text")

            st.write(user_text)

            st.subheader("Predicted Emotion")

            emoji=emotion_icons.get(
                prediction,
                "🙂"
            )

            st.success(
                f"{prediction.upper()} {emoji}"
            )

            confidence=np.max(
                probabilities
            )

            st.info(
                f"Confidence Score:{confidence:.2%}"
            )

        with col2:

            st.subheader(
                "Prediction Probabilities"
            )

            prob_df=pd.DataFrame({

                "Emotion":
                model.classes_,

                "Probability":
                probabilities

            })

            st.dataframe(
                prob_df,
                use_container_width=True
            )

            fig,ax=plt.subplots(
                figsize=(8,4)
            )

            ax.bar(
                prob_df["Emotion"],
                prob_df["Probability"]
            )

            ax.set_title(
                "Emotion Probability Distribution"
            )

            ax.set_ylabel(
                "Probability"
            )

            plt.xticks(rotation=45)

            st.pyplot(fig)


st.divider()

st.caption(
"Emotion Detection System| NLP Machine Learning Project"
)