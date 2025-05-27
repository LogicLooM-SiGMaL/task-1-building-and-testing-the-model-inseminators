#!/usr/bin/env python3
"""
Multi-Output Classification System for Incident Report Categorization
Following Kaggle notebook style with extensive EDA and multiple pipelines
"""

# %% [markdown]
# # **Multi-Output Classification for Incident Reports**
# 
# This notebook implements a machine learning pipeline to classify incident reports
# into two categories: 'Hazard Type' and 'Product Category'.
# 
# ---

# %% [markdown]
# # **Importing the Libraries**
# 
# ---

# %% [markdown]
# *Base Libraries*

# %% [code]
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import datetime
import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# *Sklearn Libraries*

# %% [code]
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler, MinMaxScaler, LabelEncoder, RobustScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import f1_score, classification_report, accuracy_score
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
import os
import joblib
import lightgbm as lgb


# %% [markdown]
# *Boosting Libraries*

# %% [code]
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

# %% [markdown]
# *LightGBM Libraries*

# %% [code]


# %% [markdown]
# # **Data Loading**
# 
# Loading the dataset into DataFrame

# %% [code]
print("=== Loading Training Data ===")
try:
    # get current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset = pd.read_csv(os.path.join(current_dir, "train.csv"))
    print(f"Dataset shape: {dataset.shape}")
    print(f"Columns: {list(dataset.columns)}")
except FileNotFoundError:
    print("Error: train.csv not found. Please ensure the file is in the current directory.")
    exit()

# %% [markdown]
# *Splitting the dataset into features and labels*
# 
# *   Features - Everything except hazard-type and product-category
# *   Labels - hazard-type and product-category (multi-output)

# %% [code]
# Define target columns
target_columns = ['hazard-type', 'product-category']

# Combine title and text columns into a single text column
if 'title' in dataset.columns and 'text' in dataset.columns:
    dataset['title and report text'] = dataset['title'] + ' ' + dataset['text']
    text_column = 'title and report text'
else:
    # Look for columns containing 'title' or 'text'
    text_columns = [col for col in dataset.columns if 'title' in col.lower() or 'text' in col.lower()]
    text_column = text_columns[0] if text_columns else None

# Separate features and labels
features = dataset.drop(target_columns, axis=1)
labels = dataset[target_columns]
print(f"Features shape: {features.shape}, Labels shape: {labels.shape}")

# %% [markdown]
# # **EDA and Feature Extraction**
# 
# ---

# %% [code]
# Display basic information about the dataset
print("\n=== Dataset Info ===")
dataset.info()

# %% [code]
# Check for missing values
print("\n=== Missing Values (%) ===")
missing_percentage = features.isnull().sum() / features.shape[0] * 100
print(missing_percentage[missing_percentage > 0].sort_values(ascending=False))

# %% [code]
# Check unique values in each column
print("\n=== Unique Values per Column ===")
print(features.nunique().sort_values(ascending=False))

# %% [markdown]
# **Target Distribution Analysis**

# %% [code]
# Plot target distribution for hazard-type
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
labels['hazard-type'].value_counts().plot(kind='bar')
plt.title('Hazard Type Distribution')
plt.xticks(rotation=45)
plt.tight_layout()

plt.subplot(1, 2, 2)
labels['product-category'].value_counts().plot(kind='bar')
plt.title('Product Category Distribution')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %% [code]
# Identify numerical and categorical columns
num_list = features.select_dtypes(include=['float64', 'int64']).columns.tolist()
cat_list = features.select_dtypes(include=['object']).columns.tolist()

# Remove text column from categorical list if it exists
if text_column and text_column in cat_list:
    cat_list.remove(text_column)

print(f"Numerical columns: {num_list}")
print(f"Categorical columns: {cat_list}")
print(f"Text column: {text_column}")

# %% [markdown]
# **Date Feature Engineering**

# %% [code]
class DateEncode(BaseEstimator, TransformerMixin):
    """Extract date features from date columns"""
    def __init__(self):
        self.date_columns = []
    
    def fit(self, X, y=None):
        # Find date columns
        for col in X.columns:
            if 'date' in col.lower() or X[col].dtype == 'object':
                try:
                    pd.to_datetime(X[col].iloc[0])
                    self.date_columns.append(col)
                except:
                    pass
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        for col in self.date_columns:
            try:
                dates = pd.to_datetime(X_copy[col])
                X_copy[f'{col}_year'] = dates.dt.year
                X_copy[f'{col}_month'] = dates.dt.month
                X_copy[f'{col}_day'] = dates.dt.day
                X_copy[f'{col}_dayofweek'] = dates.dt.dayofweek
                X_copy[f'{col}_quarter'] = dates.dt.quarter
                X_copy.drop(col, axis=1, inplace=True)
            except:
                pass
        return X_copy

# %% [markdown]
# **Text Feature Analysis**

# %% [code]
if text_column:
    # Analyze text length
    features['text_length'] = features[text_column].fillna('').apply(len)
    plt.figure(figsize=(10, 5))
    plt.hist(features['text_length'], bins=50)
    plt.title('Distribution of Text Length')
    plt.xlabel('Text Length')
    plt.ylabel('Frequency')
    plt.show()
    
    # Remove the temporary column
    features.drop('text_length', axis=1, inplace=True)

# %% [markdown]
# **Feature Engineering for Categorical Variables**

# %% [code]
# For high cardinality categorical variables, we'll group rare categories
def group_rare_categories(series, threshold=0.01):
    """Group categories that appear less than threshold% of the time"""
    value_counts = series.value_counts()
    rare_categories = value_counts[value_counts / len(series) < threshold].index
    return series.replace(rare_categories, 'Other')

# %% [markdown]
# # **Preprocessing Pipelines**
# 
# ---

# %% [markdown]
# We'll create multiple preprocessing pipelines to test different approaches

# %% [code]
# Pipeline 1: Basic preprocessing with TF-IDF for text
""" pipeline1 = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), num_list),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_list),
    ('text', TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words='english'), text_column)
])
 """
# %% [code]
# Pipeline 2: With robust scaling and higher TF-IDF features
pipeline2 = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ]), num_list),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_list),
    ('text', TfidfVectorizer(max_features=2000, ngram_range=(1, 3), stop_words='english'), text_column)
])

# %% [code]
# Pipeline 3: With MinMax scaling and KNN imputation
""" pipeline3 = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', MinMaxScaler())
    ]), num_list),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_list),
    ('text', TfidfVectorizer(max_features=1500, ngram_range=(1, 2), min_df=2, max_df=0.95), text_column)
])
 """
# %% [code]
# Store all pipelines
pipelines = {
    #'Pipeline1': pipeline1,
    'Pipeline2': pipeline2,
    #'Pipeline3': pipeline3
}

# %% [markdown]
# # **Feature Selection**
# 
# ---

# %% [code]

class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, method='kbest', k=1000):
        self.method = method
        self.k = k
        self.selector = None
    
    def fit(self, X, y=None):
        n_features = X.shape[1]
        k = min(self.k, n_features)
        
        if self.method == 'kbest':
            self.selector = SelectKBest(f_classif, k=k)
        elif self.method == 'variance':
            self.selector = VarianceThreshold(threshold=0.01)
        elif self.method == 'svd':
            self.selector = TruncatedSVD(n_components=k)
        
        # For multi-output, use the first target column
        if y is not None and isinstance(y, pd.DataFrame):
            self.selector.fit(X, y.iloc[:, 0])
        else:
            self.selector.fit(X, y)
        return self
    
    def transform(self, X):
        return self.selector.transform(X)

# %% [code]
# Create different selectors
selectors = {
    'kbest': FeatureSelector(method='kbest', k=1000)
    #variance': FeatureSelector(method='variance'),
    #'svd': FeatureSelector(method='svd', k=500)
}

# %% [markdown]
# # **Model Selection and Training**
# 
# ---

# %% [code]
# Split data
X_train, X_val, y_train, y_val = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels['hazard-type']
)
print(f"Training set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")

# Add label encoding for target variables
label_encoders = {}
y_train_encoded = pd.DataFrame()
y_val_encoded = pd.DataFrame()

for col in target_columns:
    label_encoders[col] = LabelEncoder()
    y_train_encoded[col] = label_encoders[col].fit_transform(y_train[col])
    y_val_encoded[col] = label_encoders[col].transform(y_val[col])

# Store original labels for later use
y_train_original = y_train.copy()
y_val_original = y_val.copy()

# Use encoded labels for training
y_train = y_train_encoded
y_val = y_val_encoded


# Define LightGBM specific parameters
lgb_params = {
    'boosting_type': 'gbdt',
    'objective': 'multiclass',
    'metric': 'multi_logloss',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'max_depth': -1,
    'min_child_samples': 20,
    'n_estimators': 100,
    'random_state': 42,
    'n_jobs': -1
}

# Create LightGBM model with optimized parameters
lgb_model = MultiOutputClassifier(
    lgb.LGBMClassifier(**lgb_params),
    n_jobs=-1
)

# Add the optimized LightGBM model to the models dictionary
'LightGBM_Optimized' = lgb_model

# %% [markdown]
# **Ensemble Models Configuration**

from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression

# Create base models for ensembling
base_models = {
    'rf': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'lgb': lgb.LGBMClassifier(**lgb_params),
    'xgb': XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1) if XGB_AVAILABLE else None
}

# Remove None values if XGBoost is not available
base_models = {k: v for k, v in base_models.items() if v is not None}

# Create Voting Classifier
voting_clf = VotingClassifier(
    estimators=[(name, model) for name, model in base_models.items()],
    voting='soft',
    n_jobs=-1
)

# Create multi-output voting classifier
'Voting_Ensemble' = MultiOutputClassifier(voting_clf, n_jobs=-1)

# Create Stacking Classifier
stacking_clf = StackingClassifier(
    estimators=[(name, model) for name, model in base_models.items()],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
    n_jobs=-1
)

# Create multi-output stacking classifier
'Stacking_Ensemble' = MultiOutputClassifier(stacking_clf, n_jobs=-1)

# Create Weighted Ensemble class for custom weighted averaging
class WeightedEnsemble(BaseEstimator):
    def __init__(self, models=None, weights=None):
        self.models = models
        self.weights = weights
    
    def get_params(self, deep=True):
        return {
            'models': self.models,
            'weights': self.weights
        }
    
    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        return self
    
    def fit(self, X, y):
        if self.models is None:
            raise ValueError("Models not initialized")
        if self.weights is None:
            self.weights = [1/len(self.models)] * len(self.models)
        
        for model in self.models:
            model.fit(X, y)
        return self
    
    def predict_proba(self, X):
        if self.models is None:
            raise ValueError("Models not initialized")
        
        predictions = [model.predict_proba(X) for model in self.models]
        weighted_preds = np.zeros_like(predictions[0])
        for pred, weight in zip(predictions, self.weights):
            weighted_preds += weight * pred
        return weighted_preds
    
    def predict(self, X):
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)

# Create weighted ensemble with optimized weights
weighted_base_models = [
    base_models['rf'],
    base_models['lgb']
]

if 'xgb' in base_models:
    weighted_base_models.append(base_models['xgb'])
    weights = [0.3, 0.4, 0.3]  # RF, LGB, XGB
else:
    weights = [0.4, 0.6]  # RF, LGB

weighted_ensemble = WeightedEnsemble(
    models=weighted_base_models,
    weights=weights
)

# Add weighted ensemble to models dictionary
'Weighted_Ensemble' = MultiOutputClassifier(weighted_ensemble, n_jobs=-1)

# Define models to test
models = {
    'LightGBM_Optimized': MultiOutputClassifier(
        lgb.LGBMClassifier(**lgb_params),
        n_jobs=-1
    ),
    'Voting_Ensemble': MultiOutputClassifier(voting_clf, n_jobs=-1),
    'Stacking_Ensemble': MultiOutputClassifier(stacking_clf, n_jobs=-1),
    'Weighted_Ensemble': MultiOutputClassifier(weighted_ensemble, n_jobs=-1)
}
# %% [markdown]
# **Pipeline Evaluation Function**

# %% [code]
def evaluate_pipeline(pipeline, selector, model, X_train, y_train, X_val, y_val):
    """Evaluate a complete pipeline with preprocessing, selection, and model"""
    # Create full pipeline
    full_pipeline = Pipeline([
        ('preprocessor', pipeline),
        ('selector', selector),
        ('model', model)
    ])
    
    # Fit the pipeline
    print("Fitting pipeline...")
    full_pipeline.fit(X_train, y_train)
    
    # Make predictions
    y_pred = full_pipeline.predict(X_val)
    
    # Convert predictions to DataFrame if they aren't already
    if not isinstance(y_pred, pd.DataFrame):
        y_pred = pd.DataFrame(y_pred, columns=y_val.columns)
    
    # Convert predictions back to original labels for evaluation
    y_pred_original = pd.DataFrame()
    y_val_original = pd.DataFrame()
    
    for col in target_columns:
        y_pred_original[col] = label_encoders[col].inverse_transform(y_pred[col])
        y_val_original[col] = label_encoders[col].inverse_transform(y_val[col])
    
    # Calculate F1 scores using original labels
    f1_hazard = f1_score(y_val_original['hazard-type'], y_pred_original['hazard-type'], average='macro')
    f1_product = f1_score(y_val_original['product-category'], y_pred_original['product-category'], average='macro')
    
    results = {
        'f1_hazard': f1_hazard,
        'f1_product': f1_product,
        'f1_average': (f1_hazard + f1_product) / 2,
        'pipeline': full_pipeline,
        'label_encoders': label_encoders  # Store encoders for later use
    }
    
    return results

# %% [markdown]
# **Evaluate All Combinations**

# %% [code]
# Store results
results = {}
best_score = 0
# best_pipeline = None
best_pipeline = None
best_combination = None

print("=== Evaluating Pipeline Combinations ===\n")

for pipe_name, pipeline in pipelines.items():
    for sel_name, selector in selectors.items():
        for model_name, model in models.items():
            print(f"Testing: {pipe_name} + {sel_name} + {model_name}")
            
            try:
                result = evaluate_pipeline(
                    pipeline, selector, model,
                    X_train, y_train, X_val, y_val
                )
                
                avg_f1 = result['f1_average']
                print(f"  Hazard F1: {result['f1_hazard']:.4f}")
                print(f"  Product F1: {result['f1_product']:.4f}")
                print(f"  Average F1: {avg_f1:.4f}\n")
                
                # Store results
                key = f"{pipe_name}_{sel_name}_{model_name}"
                results[key] = result
                
                # Track best combination
                if avg_f1 > best_score:
                    best_score = avg_f1
                    best_pipeline = result['pipeline']
                    best_combination = key
                    
            except Exception as e:
                print(f"  Error: {str(e)}\n")

# %% [code]
print(f"\nBest combination: {best_combination}")
print(f"Best average F1 score: {best_score:.4f}")

# %% [markdown]
# # **Final Model Training**
# 
# ---

# %% [code]
# Train the best model on full training data
print("\n=== Training Final Model ===")
# Encode the full training labels
y_full_encoded = pd.DataFrame()
for col in target_columns:
    y_full_encoded[col] = label_encoders[col].transform(labels[col])
best_pipeline.fit(features, y_full_encoded)

# Save the trained model and label encoders
print("\n=== Saving Model and Label Encoders ===")
joblib.dump(best_pipeline, "best_pipeline.joblib")
joblib.dump(label_encoders, "label_encoders.joblib")
print("Model and label encoders saved successfully!")

# %% [markdown]
# # **Prediction on Test Data**
# 
# ---

# %% [code]
# Load test data
print("\n=== Loading Test Data ===")
try:
    # get current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    test_data = pd.read_csv(os.path.join(current_dir, "test.csv"))
    
    # Combine title and text columns for test data, matching training data preprocessing
    if 'title' in test_data.columns and 'text' in test_data.columns:
        test_data['title and report text'] = test_data['title'] + ' ' + test_data['text']
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = best_pipeline.predict(test_data)
    
    # Convert predictions to DataFrame with proper column names
    predictions_df = pd.DataFrame(predictions, columns=target_columns)
    
    # Convert predictions back to original labels
    predictions_original = pd.DataFrame()
    for col in target_columns:
        predictions_original[col] = label_encoders[col].inverse_transform(predictions_df[col])
    
    # Create submission file
    submission = pd.DataFrame({
        'ID': test_data['ID'],
        'hazard': predictions_original['hazard-type'],
    })
    
    # Save submission
    current_dir = os.path.dirname(os.path.abspath(__file__))
    submission.to_csv(os.path.join(current_dir, 'test_run.csv'), index=False)
    print(f"\nPredictions saved to 'test_run.csv'")
    print(f"Submission shape: {submission.shape}")
    print("\nFirst 10 predictions:")
    print(submission.head(10))
    
except FileNotFoundError:
    print("Test file not found. Skipping prediction phase.")

# %% [markdown]
# # **Model Interpretability**
# 
# ---

# %% [code]
# Feature importance analysis (if using Random Forest)
if 'Random Forest' in best_combination:
    print("\n=== Feature Importance Analysis ===")
    # This would require additional code to extract feature names after preprocessing
    # For now, we'll skip this section

# %% [markdown]
# # **Summary**
# 
# This notebook implemented a multi-output classification system for incident reports with:
# - Extensive EDA and feature engineering
# - Multiple preprocessing pipelines
# - Feature selection techniques
# - Model comparison and selection
# - Final predictions on test data

print("\n=== Pipeline completed successfully! ===")
