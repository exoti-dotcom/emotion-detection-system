# Emotion Detection System Using NLP and Machine Learning

This project is an NLP-based machine learning application that detects emotions from text. The system takes user input text and predicts the most likely emotion using a trained machine learning model.

The project uses TF-IDF vectorization for feature extraction and Logistic Regression for emotion classification. A Streamlit web application is also included to make the model interactive and user-friendly.

## Project Overview

The goal of this project is to classify text into different emotional categories such as:

* Neutral
* Worry
* Happiness
* Sadness
* Love
* Hate

This project demonstrates the use of Natural Language Processing, machine learning classification, model saving/loading, and web app development using Streamlit.

## Features

* Text emotion classification
* TF-IDF based feature extraction
* Logistic Regression model for prediction
* SVM model also included for comparison/experimentation
* Streamlit web interface
* Prediction confidence score
* Emotion probability table
* Probability distribution chart
* Saved machine learning model using Joblib

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* TF-IDF Vectorizer
* Logistic Regression
* Support Vector Machine
* Streamlit
* Matplotlib
* Joblib

## Project Structure

```text
emotion-detection-system/
│
├── dataset/
│   ├── reduced_file.csv
│   └── tweet_emotions.csv
│
├── models/
│   ├── logistic_regression_model.pkl
│   ├── svm_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── emotion_detection_System.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## File Explanation

### `emotion_detection_System.ipynb`

This Jupyter Notebook contains the machine learning workflow. It is used for:

* Loading the dataset
* Data preprocessing
* Text cleaning
* TF-IDF vectorization
* Model training
* Model evaluation
* Saving trained models as `.pkl` files

### `app.py`

This is the Streamlit web application file. It loads the saved machine learning model and vectorizer, takes user text input, and displays the predicted emotion with confidence score and probability distribution.

### `models/`

This folder contains saved machine learning model files.

The `.pkl` files are binary files and cannot be viewed like normal text files in VS Code or GitHub. They are not meant to be edited manually.

These files are used by the Streamlit app:

```text
logistic_regression_model.pkl
tfidf_vectorizer.pkl
```

The vectorizer converts text into numerical features, and the trained model predicts the emotion.

### `dataset/`

This folder contains the CSV dataset files used for training and testing the model.

## About `.pkl` Files

The `.pkl` files are saved machine learning objects created using Joblib. They store the trained model and vectorizer so that the app can use them without retraining the model every time.

If VS Code shows a message like:

```text
The file is not displayed in the text editor because it is either binary or uses an unsupported text encoding.
```

that is normal. These files should not be opened or edited manually.

## How It Works

1. The dataset is loaded and cleaned.
2. Text data is converted into numerical features using TF-IDF Vectorization.
3. A Logistic Regression model is trained on the processed text data.
4. The trained model and TF-IDF vectorizer are saved using Joblib.
5. The Streamlit app loads the saved model and vectorizer.
6. The user enters text in the app.
7. The model predicts the emotion and displays confidence scores.

## How to Run the Project

First, install the required libraries:

```bash
pip install -r requirements.txt
```

On Mac, you can use:

```bash
/usr/bin/python3 -m pip install --user -r requirements.txt
```

Then run the Streamlit app:

```bash
streamlit run app.py
```

If the `streamlit` command does not work, use:

```bash
/usr/bin/python3 -m streamlit run app.py
```

After running, the app will open in your browser at a local address such as:

```text
http://localhost:8501
```

## Example Usage

Input text:

```text
I am feeling very happy today.
```

Possible output:

```text
Predicted Emotion: HAPPINESS
```

The app also displays:

* Confidence score
* Emotion probabilities
* Probability distribution chart

## Models Used

* Logistic Regression
* Support Vector Machine

The Streamlit app currently uses the Logistic Regression model for prediction.

## Project Purpose

This project was created for educational and portfolio purposes. It demonstrates practical implementation of NLP, machine learning classification, model saving/loading, and basic ML app deployment using Streamlit.

## Future Improvements

* Improve text preprocessing
* Add more training data
* Compare more ML models
* Add deep learning models
* Improve UI design
* Deploy the app online using Streamlit Cloud

## Disclaimer

This project is for educational and portfolio purposes only. Prediction results may not always be accurate and should not be used for professional psychological or emotional analysis.
