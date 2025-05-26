from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.decomposition import TruncatedSVD
import pandas as pd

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