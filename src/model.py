from tensorflow.keras import layers, models

def create_model(input_shape, num_classes):
    model = models.Sequential([
        # Input layer for modern Keras
        layers.Input(shape=input_shape),
        
        # CNN Layer
        layers.Conv1D(filters=64, kernel_size=1, activation='relu'),
        layers.MaxPooling1D(pool_size=1),
        
        # RNN (LSTM) Layer
        layers.LSTM(64, return_sequences=False),
        
        # Output Layer: num_classes determines the size (e.g., 10 for TON_IoT)
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax') # Softmax for multi-class
    ])
    
    model.compile(
        optimizer='adam', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    return model