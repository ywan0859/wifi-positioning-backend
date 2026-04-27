import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(csv_file):
    data = pd.read_csv(csv_file)
    features = data.iloc[:, :-2].values  #
    labels = data.iloc[:, -2:].values

    #
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    #
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test, scaler
