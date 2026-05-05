import flwr as fl
import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import os

class IDSClient(fl.client.NumPyClient):
    def __init__(self, model, x_train, y_train):
        self.model = model
        self.x_train = x_train
        self.y_train = y_train

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(self.x_train, self.y_train, epochs=1, batch_size=32, verbose=0)
        return self.model.get_weights(), len(self.x_train), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.x_train, self.y_train, verbose=0)
        
        try:
            os.makedirs("ppt_outputs", exist_ok=True)
            
            predictions = self.model.predict(self.x_train, verbose=0)
            
            y_pred = np.argmax(predictions, axis=1)
            
            if len(self.y_train.shape) > 1 and self.y_train.shape[1] > 1:
                y_true = np.argmax(self.y_train, axis=1)
            else:
                y_true = self.y_train

            # Output 1: Classification Report (Precision, Recall, F1)
            report = classification_report(y_true, y_pred)
            with open("ppt_outputs/classification_report.txt", "w") as f:
                f.write("Federated Learning Final Classification Report\n")
                f.write("==============================================\n")
                f.write(report)

            # Output 2: Confusion Matrix Heatmap
            cm = confusion_matrix(y_true, y_pred)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        cbar_kws={'label': 'Number of Predictions'})
            plt.title("Federated Learning: Confusion Matrix", fontweight='bold', fontsize=14)
            plt.ylabel('Actual True Label', fontsize=12)
            plt.xlabel('AI Predicted Label', fontsize=12)
            plt.tight_layout()
            plt.savefig("ppt_outputs/confusion_matrix.png", dpi=300)
            plt.close()
            
        except Exception as e:
            print(f"[-] Could not generate advanced metrics: {e}")

        return float(loss), len(self.x_train), {"accuracy": float(accuracy)}