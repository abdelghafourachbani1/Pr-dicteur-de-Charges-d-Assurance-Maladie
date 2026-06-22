from preprocess import preprocess_data
from pipeline import create_pipline


def train_model(model, X_train, y_train):
    pipeline = create_pipline(model)
    pipeline.fit(X_train,y_train)

    return pipeline

def train_and_predict(model):
    X_train, X_test, y_train, y_test = preprocess_data()
    pipeline = train_model(model,X_train,y_train)
    y_pred = pipeline.predict(X_test)

    return y_test, y_pred
