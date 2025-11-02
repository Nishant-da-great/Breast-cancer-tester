
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier

# loading data
bccsv = pd.read_csv('breast-cancer.csv')
bccsv.drop(columns=['id'], inplace=True)

# label encoder
label_encoder = LabelEncoder()
bccsv['diagnosis'] = label_encoder.fit_transform(bccsv['diagnosis'])

# Selectdc top 5 features
selected_features = [
    'radius_worst',
    'perimeter_worst',
    'area_worst',
    'concavity_worst',
    'concave points_worst'
]

X_bc = bccsv[selected_features]
y_bc = bccsv['diagnosis']

# train test Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_bc, y_bc, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train KNN model
knn_model = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn_model.fit(X_train_scaled, y_train)


# joblib stuff 

joblib.dump(knn_model, 'neigh_model.joblib')
joblib.dump(label_encoder, 'label_encoder.joblib')
joblib.dump(scaler, 'scaler.joblib')

print(" Model training complete and files saved successfully!")
