from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from .base_model import BaseModel


class NaiveBayesModel(BaseModel):

    def __init__(self, scale_features=False):
        self.scale_features = scale_features
        self.pipeline = None

    def _build_pipeline(self, X):
        numeric = X.select_dtypes(include=["int64", "float64"]).columns
        categorical = X.select_dtypes(include=["object", "category"]).columns

        num_transformer = StandardScaler() if self.scale_features else "passthrough"

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_transformer, numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
            ],
            remainder="drop"
        )

        model = GaussianNB()

        self.pipeline = Pipeline(steps=[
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

    def get_params(self, deep=True):
        return {
            "scale_features": self.scale_features
        }
