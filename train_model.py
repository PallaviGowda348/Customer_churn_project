import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# Sample dataset
data = {
    'Age': [25, 45, 30, 50, 28, 35, 40, 29],
    'Balance': [10000, 50000, 20000, 70000, 15000, 30000, 60000, 18000],
    'Tenure': [1, 10, 3, 15, 2, 5, 12, 3],
    'NumOfProducts': [1, 2, 1, 3, 1, 2, 3, 1],
    'HasCrCard': ['Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'No'],
    'IsActiveMember': ['No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'No'],
    'Exited': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'No', 'Yes']
}

df = pd.DataFrame(data)

# Encoding
le_card = LabelEncoder()
le_active = LabelEncoder()
le_exit = LabelEncoder()

df['HasCrCard'] = le_card.fit_transform(df['HasCrCard'])
df['IsActiveMember'] = le_active.fit_transform(df['IsActiveMember'])
df['Exited'] = le_exit.fit_transform(df['Exited'])

X = df.drop('Exited', axis=1)
y = df['Exited']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Create folder safely
os.makedirs("model", exist_ok=True)

# Save model
with open("model/model.pkl", "wb") as file:
    pickle.dump(model, file)