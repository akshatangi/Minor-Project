import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess(file_path):
    df = pd.read_csv(file_path)
    
    # Drop irrelevant features
    df = df.drop(columns=['ts', 'src_ip', 'dst_ip', 'src_port', 'dst_port'], errors='ignore')
    
    # Encode categorical features
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        if col != 'type': # Don't encode the target here if we do it separately
            df[col] = le.fit_transform(df[col].astype(str))
            
    # Target: Use 'type' for multi-class classification
    le_y = LabelEncoder()
    y = le_y.fit_transform(df['type'].astype(str)) # Encodes attack names to 0-9
    num_classes = len(le_y.classes_)
    
    # Features
    X = df.drop(columns=['label', 'type']).values
    
    # Normalize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Reshape for CNN-RNN
    X = np.reshape(X, (X.shape[0], 1, X.shape[1]))
    
    return X, y, num_classes # Return num_classes to main.py