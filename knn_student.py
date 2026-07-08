#calling libraries

import pandas as pd
import matplotlib as mp
from sklearn.neighbors import KNeighborsClassifier

#loading data
data = pd.DataFrame({
    "hours": [
        1.0,1.2,1.5,1.8,2.0,2.1,2.3,2.5,2.7,2.9,
        3.0,3.1,3.3,3.5,3.6,3.8,4.0,4.1,4.2,4.4,
        4.5,4.6,4.8,5.0,5.1,5.3,5.5,5.6,5.8,
        6.1,6.3,6.5,6.6,6.8,7.0,7.1,7.3,7.5,7.6,
        7.8,8.0,8.2,8.4,8.5,8.7,9.0,9.2,9.5,10.0
    ],
    "pass": [
        0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,
        1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1
    ]
})


#viewing data
print(data.head())
print(data.tail())

#calling model
model = KNeighborsClassifier(n_neighbors=4)

#input data and output data
X = data[["hours"]]
y = data["pass"]
model.fit(X, y)

#loading new data for prediction
new_student = pd.DataFrame({
    "hours": [1]
})

#predicting the output
prediction = model.predict(new_student)

print(prediction)
#if the output is 0 then the student will fail and if the output is 1 then the student will pass 