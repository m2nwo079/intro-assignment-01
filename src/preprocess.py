from src.data import load_data, get_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.preprocessing import LabelEncoder, StandardScaler


def preprocess(X, y, idx_train, idx_val, idx_test):
    X_train = X.iloc[idx_train]
    X_val = X.iloc[idx_val]
    X_test = X.iloc[idx_test]
    y_train = y.iloc[idx_train]
    y_val = y.iloc[idx_val]
    y_test = y.iloc[idx_test]

    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    encoder = LabelEncoder()
    encoder.fit(y_train)
    y_train_encoded = encoder.transform(y_train)
    y_val_encoded = encoder.transform(y_val)
    y_test_encoded = encoder.transform(y_test)

    return X_train, X_val, X_test, encoder, y_train_encoded, y_val_encoded, y_test_encoded, idx_train, idx_val, idx_test