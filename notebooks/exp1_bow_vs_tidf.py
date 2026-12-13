# Import necessary libraries
import mlflow
from mlflow.xgboost import log_model as log_xgboost_model
from mlflow.sklearn import log_model
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np
import os

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("BOW VS TI-DIF")


df = pd.read_csv('https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv').drop(columns=['tweet_id'])
df.head()


# Data Preprocessing 

# Define text preprocessing functions
def lemmatization(text):
    """Lemmatize the text."""
    lemmatizer = WordNetLemmatizer()
    text = text.split()
    text = [lemmatizer.lemmatize(word) for word in text]
    return " ".join(text)


def remove_stop_words(text):
    """Remove stop words from the text."""
    stop_words = set(stopwords.words("english"))
    text = [word for word in str(text).split() if word not in stop_words]
    return " ".join(text)


def removing_numbers(text):
    """Remove numbers from the text."""
    text = ''.join([char for char in text if not char.isdigit()])
    return text


def lower_case(text):
    """Convert text to lower case."""
    text = text.split()
    text = [word.lower() for word in text]
    return " ".join(text)

def removing_punctuations(text):
    """Remove punctuations from the text."""
    text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
    text = text.replace(':', "")
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def removing_urls(text):
    """Remove URLs from the text."""
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)


def normalize_text(df):
    """Normalize the text data."""
    try:
        df['content'] = df['content'].apply(lower_case)
        df['content'] = df['content'].apply(remove_stop_words)
        df['content'] = df['content'].apply(removing_numbers)
        df['content'] = df['content'].apply(removing_punctuations)
        df['content'] = df['content'].apply(removing_urls)
        df['content'] = df['content'].apply(lemmatization)
        return df
    except Exception as e:
        print(f'Error during text normalization: {e}')
        raise


df = normalize_text(df)


x = df['sentiment'].isin(['happiness' , 'sadness'])
df = df[x]

df['sentiment'] = df['sentiment'].replace({'happiness': 1 , 'sadness': 0}).astype('Int64')


vectorizers = {
    "BOW": CountVectorizer(),
    "TIDIF": TfidfVectorizer()
}

# Define algorithms
algorithms = {
    "LogisticRegression": LogisticRegression(),
    "MultinomialNB": MultinomialNB(),
    "XGBoost": XGBClassifier(),
    "RandomForest": RandomForestClassifier(),
    "GradientBoosting": GradientBoostingClassifier(),
}


# Start the parent run
with mlflow.start_run(run_name="All Experiments") as parent_run:
    # Loop through algorithms and feature extraction methods (child runs)
    for algo_name, algorithm in algorithms.items():
        for vec_name, vectorizer in vectorizers.items():
            with mlflow.start_run(run_name=f"{algo_name} with {vec_name}", nested=True,) as child_run:
                X = vectorizer.fit_transform(df["content"])
                y = df["sentiment"]

                X_train, X_test, y_train, y_test = train_test_split( X,y,test_size=0.2, random_state=42 )
                
                
                                
                # Log preprocessing parameters
                mlflow.log_param("vectorizer", vec_name)
                mlflow.log_param("algorithm", algo_name)
                mlflow.log_param("test_size", 0.2)

                # Model training
                model = algorithm
                model.fit(X_train, y_train)
                
                # Log model parameters
                if algo_name == "LogisticRegression":
                    mlflow.log_param("C", model.C)
                elif algo_name == "MultinomialNB":
                    mlflow.log_param("alpha", model.alpha)
                elif algo_name == "XGBoost":
                    mlflow.log_param("n_estimators", model.n_estimators)
                    mlflow.log_param("learning_rate", model.learning_rate)
                elif algo_name == "RandomForest":
                    mlflow.log_param("n_estimators", model.n_estimators)
                    mlflow.log_param("max_depth", model.max_depth)
                elif algo_name == "GradientBoosting":
                    mlflow.log_param("n_estimators", model.n_estimators)
                    mlflow.log_param("learning_rate", model.learning_rate)
                    mlflow.log_param("max_depth", model.max_depth)
                
                
                # Model evaluation
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)   
            
                # Log evaluation metrics
                mlflow.log_metric("accuracy", float(accuracy))
                mlflow.log_metric("precision", float(precision))
                mlflow.log_metric("recall", float(recall))
                mlflow.log_metric("f1_score", float(f1))
            
            
                # Log Model
                if algo_name == "XGBoost":
                    log_xgboost_model(
                        xgb_model=model,
                        name="model",
                        model_format="json"
                    )
                    
                elif algo_name in {"RandomForest", "GradientBoosting"}:
                    log_model(
                    model,
                    name="model",
                    skops_trusted_types=["sklearn.tree._tree.Tree"])    
                else:
                    log_model(model, name="model") 
            
            
                # save and log the notebook
                mlflow.log_artifact(__file__)
            
            
                    # Print the results for verification
                print(f"Algorithm: {algo_name}, Feature Engineering: {vec_name}")
                print(f"Accuracy: {accuracy}")
                print(f"Precision: {precision}")
                print(f"Recall: {recall}")
                print(f"F1 Score: {f1}")
                        