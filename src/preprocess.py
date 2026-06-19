import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data():

    # Load data
    df = pd.read_csv('data/assurance_maladie.csv')

    # Handle duplicates
    df = df.drop_duplicates()

    # Handle missing values
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Encoding
    df['sex'] = df['sex'].map({'male': 1,'female': 0})
    df['smoker'] = df['smoker'].map({'yes': 1,'no': 0})
    df = pd.get_dummies(df,columns=['region'],dtype=int)

    # Split X and y
    X = df.drop('charges', axis=1)
    y = df['charges']

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test