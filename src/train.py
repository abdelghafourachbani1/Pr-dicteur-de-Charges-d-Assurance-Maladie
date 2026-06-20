from preprocess import preprocess_data
from sklearn.linear_model import LinearRegression

def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model

def train_and_predict():
    X_train, X_test, y_train, y_test = preprocess_data()
    model = LinearRegression()
    model = train_model(model,X_train,y_train)
    y_pred = model.predict(X_test)
    
    return y_test, y_pred

if __name__ == "__main__":
    y_test,y_pred = train_and_predict()
    print(y_pred[:5])