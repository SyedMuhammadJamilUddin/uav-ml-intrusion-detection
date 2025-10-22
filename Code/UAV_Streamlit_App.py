import numpy as np
import pandas as pd
import h5py
import streamlit as st
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import time


def randomforest_function(X_train_pca, X_test_pca, y_train, y_test):
    # Hyperparameter grid for dataset
    param_grid = {
        'n_estimators': [50, 100],  # Number of trees in the forest
        'max_depth': [10, 20],  # Depth of each tree
        'criterion': ['gini', 'entropy']  # Splitting criteria
    }

    # Initialize Random Forest Model
    rf = RandomForestClassifier(random_state=42)

    # Hyperparameter tuning and model training for Dataset
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=2)
    grid_search.fit(X_train_pca, y_train)

    # Best Hyperparameters for Dataset
    best_params = grid_search.best_params_
    print("\nBest Hyperparameters for Dataset:", best_params)

    # Train Final Model with Best Parameters
    best_rf = RandomForestClassifier(**best_params, random_state=42)
    best_rf.fit(X_train_pca, y_train)

    # Predictions
    rf_preds = best_rf.predict(X_test_pca)

    # Evaluation Metrics
    rf_accuracy = accuracy_score(y_test, rf_preds)
    rf_precision = precision_score(y_test, rf_preds, average='weighted')
    rf_recall = recall_score(y_test, rf_preds, average='weighted')
    rf_f1 = f1_score(y_test, rf_preds, average='weighted')

    # Convert y_test to integer if needed
    y_test = y_test.astype(int)

    # ROC-AUC (Binary Classification - applies when there are 2 unique classes)
    if len(set(y_train)) == 2:
        rf_roc_auc = roc_auc_score(y_test, best_rf.predict_proba(X_test_pca)[:, 1])

    # Display Evaluation Results
    print("\nRandom Forest Model Evaluation")
    st.write("Accuracy:", rf_accuracy)
    st.write("Precision:", rf_precision)
    st.write("Recall:", rf_recall)
    st.write("F1 Score:", rf_f1)
    st.write("ROC-AUC:", rf_roc_auc)

    # Compute confusion matrix
    conf_matrix = confusion_matrix(y_test, rf_preds)

    # Display matrix as text
    st.subheader("Confusion Matrix:")
    st.text(conf_matrix)

    # Display matrix as plot
    st.subheader("Confusion Matrix Plot:")
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    fig, ax = plt.subplots()
    disp.plot(ax=ax)
    st.pyplot(fig)

def Isolationforest_function(X_train, X_test, y_train, y_test):
    # Hyperparameter grid for Isolation Forest
    param_grid = {
        'n_estimators': [50, 100],  # Number of trees in the forest
        'max_samples': ['auto', 0.8],  # Number of samples to draw for each tree
        'contamination': ['auto', 0.1],  # Proportion of outliers in the data
    }

    # Initialize Isolation Forest Model
    iso_forest = IsolationForest(random_state=42)

    # Grid Search for dataset (X_train, y_train)
    grid_search = GridSearchCV(iso_forest, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=2)
    grid_search.fit(X_train, y_train)

    # Best Parameters for dataset
    best_params = grid_search.best_params_
    print("Best Hyperparameters for Unidirectional Dataset:", best_params)

    # Train final model for dataset with best parameters
    best_iso_forest = IsolationForest(**best_params, random_state=42)
    best_iso_forest.fit(X_train)

    # Predictions for dataset
    iso_preds = best_iso_forest.predict(X_test)

    # Convert predictions to binary (1 for outlier, 0 for inlier)
    iso_preds_binary = (iso_preds == -1).astype(int)

    # Evaluation Metrics for dataset
    iso_accuracy = accuracy_score(y_test, iso_preds_binary)
    iso_precision = precision_score(y_test, iso_preds_binary, average='weighted')
    iso_recall = recall_score(y_test, iso_preds_binary, average='weighted')
    iso_f1 = f1_score(y_test, iso_preds_binary, average='weighted')
    iso_roc_auc = roc_auc_score(y_test, iso_preds_binary)

    # Display Evaluation Results for dataset
    print("\nIsolation Forest Model Evaluation")
    st.write("Accuracy:", iso_accuracy)
    st.write("Precision:", iso_precision)
    st.write("Recall:", iso_recall)
    st.write("F1 Score:", iso_f1)
    st.write("ROC-AUC:", iso_roc_auc)

    # Compute confusion matrix
    conf_matrix = confusion_matrix(y_test, iso_preds_binary)

    # Display matrix as text
    st.subheader("Confusion Matrix:")
    st.text(conf_matrix)

    # Display matrix as plot
    st.subheader("Confusion Matrix Plot:")
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    fig, ax = plt.subplots()
    disp.plot(ax=ax)
    st.pyplot(fig)

def cnn_function(X_train, X_test, y_train, y_test):
    # Reshape Input Data for CNN
    X_train_cnn = np.expand_dims(X_train, axis=-1)
    X_test_cnn = np.expand_dims(X_test, axis=-1)

    # Encode Labels for both datasets
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)


    # One-Hot Encoding for both datasets
    num_classes = len(np.unique(y_train_encoded))

    y_train_one_hot = to_categorical(y_train_encoded, num_classes)
    y_test_one_hot = to_categorical(y_test_encoded, num_classes)

    num_classes = y_train_one_hot.shape[1]

    # CNN Model Architecture
    def create_cnn(filters=32, kernel_size=3, dense_units=64, dropout_rate=0.3):
        model = keras.Sequential([
            layers.Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', input_shape=(X_train_cnn.shape[1], 1)),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(filters=filters*2, kernel_size=kernel_size, activation='relu'),
            layers.MaxPooling1D(pool_size=2),
            layers.Flatten(),
            layers.Dense(dense_units, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model

   # Build and Train Model
    model = create_cnn()
    start_time = time.time()
    history = model.fit(X_train_cnn, y_train_one_hot, epochs=10, batch_size=32, validation_split=0.2, verbose=1)
    training_time = time.time() - start_time
    st.write("Hyperparameter Tuning Time:", training_time, "seconds")

    # Prediction
    start_time = time.time()
    y_pred = model.predict(X_test_cnn)
    prediction_time = time.time() - start_time
    st.write("Prediction Time:", prediction_time, "seconds")
    # print(f"Prediction Time: {prediction_time:.2f} seconds")

    # Class-wise Prediction
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Evaluation Metrics
    accuracy_cnn = accuracy_score(y_test_encoded, y_pred_classes)
    precision_cnn = precision_score(y_test_encoded, y_pred_classes, average='weighted')
    recall_cnn = recall_score(y_test_encoded, y_pred_classes, average='weighted')
    f1_cnn = f1_score(y_test_encoded, y_pred_classes, average='weighted')
    roc_auc_cnn = roc_auc_score(y_test_one_hot, y_pred, multi_class='ovr')

    # st.write("Best Parameters for Dataset:", grid_search.best_params_)
    st.write("Accuracy:", accuracy_cnn)
    st.write("Precision:", precision_cnn)
    st.write("Recall:", recall_cnn)
    st.write("F1 Score:", f1_cnn)
    st.write("ROC-AUC:", roc_auc_cnn)

    # Compute confusion matrix
    conf_matrix = confusion_matrix(y_test_encoded, y_pred_classes)

    # Display matrix as text
    st.subheader("Confusion Matrix:")
    st.text(conf_matrix)

    # Display matrix as plot
    st.subheader("Confusion Matrix Plot:")
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    fig, ax = plt.subplots()
    disp.plot(ax=ax)
    st.pyplot(fig)

    st.title("Training History Visualization")

    # Plot Accuracy & Loss
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy Plot
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Epoch-wise Accuracy (Unidirectional CNN)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()

    # Loss Plot
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Epoch-wise Loss (Unidirectional CNN)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()

    plt.tight_layout()
    st.pyplot(fig)




st.title("UAV Dataset Prediction")

# Function to load .mat data
def load_hdf5_data(file, key='data_tr'):
    with h5py.File(file, 'r') as f:
        return pd.DataFrame(f[key][()]).T

st.title("Upload and Read .mat HDF5 File")

# Upload file through Streamlit
uploaded_file = st.file_uploader("Choose a .mat file", type="mat")

if uploaded_file:
    try:
        # Load and display data
        train_dataframes = load_hdf5_data(uploaded_file, key='data_tr')  # adjust 'data' key as needed
        st.write("Train Data Preview:", train_dataframes.head())

        test_dataframes = load_hdf5_data(uploaded_file, key='data_te')  # adjust 'data' key as needed
        st.write("Test Data Preview:", test_dataframes.head())

        # train_dataframes.columns = list(map(str, train_dataframes.columns))

        X_train = train_dataframes.drop(columns=[len(train_dataframes.columns)-1])  
        y_train = train_dataframes[len(train_dataframes.columns)-1]  
        X_test = test_dataframes.drop(columns=[len(train_dataframes.columns)-1])  
        y_test = test_dataframes[len(train_dataframes.columns)-1]


        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Apply PCA separately for unidirectional dataset
        pca = PCA(n_components=0.95)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        
        st.subheader("Model Evaluation")
        st.subheader("-----------------")
        st.subheader("Random Forest")
        randomforest_function(X_train_pca, X_test_pca, y_train, y_test)
        
        st.subheader("Isolation Forest")
        # Isolationforest_function(X_train, X_test, y_train, y_test)
        Isolationforest_function(X_train_pca, X_test_pca, y_train, y_test)
        st.subheader("CNN")
        # cnn_function(X_train, X_test, y_train, y_test)
        cnn_function(X_train_pca, X_test_pca, y_train, y_test)

    except Exception as e:
        st.error(f"Error loading or processing file: {e}")



