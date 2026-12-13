#!/usr/bin/env python
# coding: utf-8

# In[44]:


# baseline model

import mlflow
import pandas as pd
from mlflow.sklearn import log_model
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re
import string
from nltk. corpus import stopwords
from nltk. stem import WordNetLemmatizer
import numpy as np


# In[45]:


df = pd.read_csv('https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv').drop(columns=['tweet_id'])
df.head()


# In[46]:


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
    text = re.sub('\s+', ' ', text).strip()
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




# In[47]:


df = normalize_text(df)
df.head()


# In[48]:


df['sentiment'].value_counts()


# In[49]:


x = df['sentiment'].isin(['happiness' , 'sadness'])
df = df[x]


# In[50]:


df['sentiment'] = df['sentiment'].replace({'happiness': 1 , 'sadness': 0}).astype('Int64')
df.head()


# In[51]:


vectorizer = CountVectorizer(max_features=1000)
X = vectorizer.fit_transform(df['content'])
y = df['sentiment']


# In[52]:


X_train , X_test , y_train , y_test = train_test_split(X , y , test_size=0.2 , random_state=42)


# In[53]:


print(df["sentiment"].dtype, y_train.dtype)


# In[ ]:


with mlflow.start_run():
    # Log Processing Parameters
    mlflow.log_param("vectorizer", "CountVectorizer")
    mlflow.log_param("num_features", 1000)
    mlflow.log_param("test_size", 0.2)

    # model building and training 
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # model log parameters 
    mlflow.log_param("model" , "Losgistic Regression")

    # model evaluation 
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # log evaluation metrics
    mlflow.log_metric("accuracy" , float(accuracy))
    mlflow.log_metric("precision" , float(precision))
    mlflow.log_metric("recall" , float(recall))
    mlflow.log_metric("f1" , float(f1))

    #log model
    mlflow.sklearn.log_model(model, "model")

    # save and log the notebook 
    import os 
    notebook_path = "exp1_baseline_model.ipynb"
    os.system(f"jupyter nbconvert --to script {notebook_path}")    
    mlflow.log_artifact(notebook_path)

    # print the results for verification
    print(f"accuracy: {accuracy}")
    print(f"precision: {precision}")
    print(f"recall: {recall}")
    print(f"f1: {f1}")


# In[ ]:




