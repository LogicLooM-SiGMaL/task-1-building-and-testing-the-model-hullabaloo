!pip install lightgbm

import pandas as pd
import numpy as np
import re
import string
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.utils import shuffle
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# load data
df = pd.read_csv('train.csv')

# Text cleaner class------------------------------------------------------------------------------------------------------
class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.pattern = re.compile(f"[{re.escape(string.punctuation)}]")

    def fit(self, X, y=None): return self
    def transform(self, X):
        return X.apply(lambda text: self.pattern.sub(" ", str(text).lower()))

# Load data------------------------------------------------------------------------------------------------------

df = df[~df['hazard-type'].isin(['0', 'NB', np.nan])]
df = df[~df['product-category'].isin(['0', np.nan])]
valid_products = df['product-category'].value_counts()
df = df[df['product-category'].isin(valid_products[valid_products >= 10].index)]
df = shuffle(df, random_state=42)


# Combining text column for product-category------------------------------------------------------------------------------------------------------
df['full_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')

# Separate inputs and outputs------------------------------------------------------------------------------------------------------
X = df[['year', 'month', 'day', 'country', 'title', 'text', 'full_text']]
y_hazard = df['hazard-type']
y_product = df['product-category']

X_train_h, X_val_h, y_train_h, y_val_h = train_test_split(X, y_hazard, test_size=0.2, stratify=y_hazard, random_state=42)
X_train_p, X_val_p, y_train_p, y_val_p = train_test_split(X, y_product, test_size=0.2, stratify=y_product, random_state=42)

# Hazard model pipeline------------------------------------------------------------------------------------------------------
title_text_pipeline_h = Pipeline([
    ('cleaner', TextCleaner()),
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=1000, ngram_range=(1, 2))),
    ('select', SelectKBest(chi2, k=700))
])
body_text_pipeline_h = Pipeline([
    ('cleaner', TextCleaner()),
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=3000, ngram_range=(1, 3), min_df=2)),
    ('select', SelectKBest(chi2, k=1500))
])
preprocessor_h = ColumnTransformer([
    ('num', StandardScaler(), ['year', 'month', 'day']),
    ('cat', OneHotEncoder(handle_unknown='ignore'), ['country']),
    ('title_tfidf', title_text_pipeline_h, 'title'),
    ('text_tfidf', body_text_pipeline_h, 'text')
])
hazard_model = make_pipeline(
    preprocessor_h,
    LGBMClassifier(
        random_state=42,
        class_weight='balanced',
        verbose=-1,
        n_jobs=-1
    )
)

# Product model pipeline ----------------------------------------------------------------------------------------
full_text_pipeline_p = Pipeline([
    ('cleaner', TextCleaner()),
    ('tfidf', TfidfVectorizer(
        stop_words='english',
        max_features=8000,
        ngram_range=(1, 3),
        analyzer='char_wb',  
        min_df=2
    )),
    ('select', SelectKBest(chi2, k=3000))
])
preprocessor_p = ColumnTransformer([
    ('num', StandardScaler(), ['year', 'month', 'day']),
    ('cat', OneHotEncoder(handle_unknown='ignore'), ['country']),
    ('fulltext', full_text_pipeline_p, 'full_text')
])
product_model = make_pipeline(
    preprocessor_p,
    LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=30,
        max_depth=12,
        min_child_samples=50,
        feature_fraction=0.7,
        bagging_fraction=0.7,
        bagging_freq=5,
        reg_alpha=0.3,
        reg_lambda=0.3,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
)

# Fit, predict ------------------------------------------------------------------------------------------------------
hazard_model.fit(X_train_h, y_train_h)
product_model.fit(X_train_p, y_train_p)

hazard_preds = hazard_model.predict(X_val_h)
product_preds = product_model.predict(X_val_p)

hazard_f1 = f1_score(y_val_h, hazard_preds, average='macro')
product_f1 = f1_score(y_val_p, product_preds, average='macro')

# f1-score
print("Hazard-type Macro F1-score:", round(hazard_f1, 4))
print("Product-category Macro F1-score:", round(product_f1, 4))# Please write your code for the best performing system here ...
