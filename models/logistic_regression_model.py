from sklearn.linear_model import LogisticRegression
from .base_model import BaseModel
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

class LogisticRegressionModel(BaseModel):
    def __init__(self, max_iter=1000, C=1.0, random_state=42, scale_features = False):
        self.max_iter = max_iter
        self.C = C
        self.random_state = random_state
        self.pipeline = None
        self.scale_features = scale_features
    
    def _build_pipeline(self, X):
        numeric = X.select_dtypes(include=["int64", "float64"]).columns
        categorical = X.select_dtypes(include=["object", "category"]).columns

        num_transformer = StandardScaler() if self.scale_features else "passthrough"
        cat_transformer = OneHotEncoder(handle_unknown="ignore")
        
        preprocessor = ColumnTransformer([
            ("num", num_transformer, numeric),
            ("cat", cat_transformer, categorical)
        ])

        model = LogisticRegression(
            max_iter=self.max_iter,
            C=self.C,
            random_state=self.random_state,
            class_weight="balanced"
        )

        self.pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])
    
    def train(self, X_train, y_train):
        self._build_pipeline(X_train)
        self.pipeline.fit(X_train, y_train)
    
    def predict(self, X):
        return self.pipeline.predict(X)
    
    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)
    
    def get_params(self):
        return self.pipeline.get_params()

    