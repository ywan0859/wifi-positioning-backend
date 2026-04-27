# Train models script
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from api.models import WiFiData

# Load survey data
survey_data = WiFiData.objects.values('ssid', 'bssid', 'rssi', 'x', 'y')

# Prepare data for training
X = survey_data[['ssid', 'bssid', 'rssi']]
y = survey_data[['x', 'y']]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train KNN model
knn_model = KNeighborsRegressor(n_neighbors=3)
knn_model.fit(X_train, y_train)

# Train Random Forest model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
