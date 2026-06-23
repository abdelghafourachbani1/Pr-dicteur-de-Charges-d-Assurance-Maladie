import joblib
from comparaison import xgb_model

joblib.dump(xgb_model,'model.pkl')
print('model saaved successfuly')