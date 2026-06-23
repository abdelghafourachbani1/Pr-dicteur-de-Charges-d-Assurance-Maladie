import joblib
import pandas as pd

model = joblib.load("model.pkl")

data = {
    "age": [35],
    "sex": [1],
    "bmi": [27],
    "children": [2],
    "smoker": [0],
    "region_northeast": [0],
    "region_northwest": [1],
    "region_southeast": [0],
    "region_southwest": [0]
}
df = pd.DataFrame(data)
prediction = model.predict(df)
print("Estimated charges:",prediction[0])



# import joblib
# import pandas as pd


# model = joblib.load("model.pkl")


# age = int(input("Age: "))
# sex = int(input("Sex (male=1, female=0): "))
# bmi = float(input("BMI: "))
# children = int(input("Children: "))
# smoker = int(input("Smoker (yes=1, no=0): "))

# region = input(
#     "Region (northeast, northwest, southeast, southwest): "
# )


# data = {
#     "age": [age],
#     "sex": [sex],
#     "bmi": [bmi],
#     "children": [children],
#     "smoker": [smoker],
#     "region_northeast": [0],
#     "region_northwest": [0],
#     "region_southeast": [0],
#     "region_southwest": [0]
# }


# data[f"region_{region}"] = 1


# df = pd.DataFrame(data)

# prediction = model.predict(df)

# print(
#     f"\nEstimated charges: {prediction[0]:.2f}"
# )