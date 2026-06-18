import pandas as pd
from sklearn.model_selection import train_test_split

# load the data
df = pd.read_csv('../data/assurance_maladie.csv')

#handel duplication
df = df.drop_duplicates()
print(df.duplicated().sum())

#Encoding
df['sex'] = df['sex'].map({'male' : 1,'female' : 0})
df['smoker'] = df['smoker'].map({'yes': 1,'no': 0})
df = pd.get_dummies(df, columns=['region'], dtype=int)

#split data 
X = df.drop('charges', axis=1)
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)



