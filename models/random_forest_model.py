from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from .base_model import BaseModel


class RandomForestModel(BaseModel):

    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.pipeline = None

    def _build_pipeline(self, X):
        categorical = X.select_dtypes(include=["object", "category"]).columns

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
            ],
            remainder="passthrough"
        )

        model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            max_features="sqrt", 
            min_samples_split=10,
            min_samples_leaf=4
        )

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
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "random_state": self.random_state
        }

    def get_feature_importances(self):
        return self.pipeline.named_steps["model"].feature_importances_
