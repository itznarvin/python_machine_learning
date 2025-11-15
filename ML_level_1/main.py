import numpy as np
import pandas as pd
import matplotlib.pyplot as pit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Example dataset

hours = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
scores = np.array([50, 55, 65, 70, 75, 85])

x_train, x_test, y_train, y_test = train_test_split(
    hours, scores, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(x_train, y_train)

prediction = model.predict([[7]])
print ("Predicted score:", prediction[0])

pit.scatter(hours, scores)
pit.plot(hours, model.predict(hours))
pit.xlabel("Hours Studied")
pit.ylabel("Exam Score")
pit.title("Linear Regression Example")
pit.show()