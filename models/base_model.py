from abc import ABC, abstractmethod

class BaseModel(ABC):
    """
        Base model abstract class to define model structure
    """
    @abstractmethod
    def train(self, X_train, y_train):
        pass
    
    @abstractmethod
    def predict(self, X):
        pass
    
    @abstractmethod
    def predict_proba(self, X):
        pass
    
    @abstractmethod
    def get_params(self):
        pass