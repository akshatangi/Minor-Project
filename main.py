import multiprocessing
import time
import flwr as fl
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

from src.server import start_fl_server
from src.client import IDSClient
from src.preprocess import load_and_preprocess
from src.model import create_model

def generate_ppt_graphs(history):
    """
    Takes the Flower History object and generates beautiful, high-res 
    graphs for the presentation.
    """
    print("\n[+] Generating PPT-ready visualizations...")
    os.makedirs("ppt_outputs", exist_ok=True)
    
    sns.set_theme(style="whitegrid", context="talk")
    
    # 1. Extract Metrics from Flower History
    rounds_loss, loss_vals = zip(*history.losses_distributed)
    
    acc_data = history.metrics_distributed.get("accuracy", [])
    if acc_data:
        rounds_acc, acc_vals = zip(*acc_data)
    else:
        rounds_acc, acc_vals = [], []

    # 2. Plot 1: Federated Training Loss
    plt.figure(figsize=(10, 6))
    sns.lineplot(x=rounds_loss, y=loss_vals, marker="o", color="#e74c3c", linewidth=2.5, markersize=8)
    plt.title("Federated Learning: Aggregated Loss per Round", fontweight='bold', fontsize=16)
    plt.xlabel("Communication Round", fontsize=14)
    plt.ylabel("Loss", fontsize=14)
    plt.xticks(rounds_loss) # Ensure integer ticks
    plt.tight_layout()
    plt.savefig("ppt_outputs/fl_loss_graph.png", dpi=300) 
    plt.close()

    # 3. Plot 2: Federated Training Accuracy (If available)
    if acc_vals:
        plt.figure(figsize=(10, 6))
        sns.lineplot(x=rounds_acc, y=acc_vals, marker="s", color="#2ecc71", linewidth=2.5, markersize=8)
        plt.title("Federated Learning: Aggregated Accuracy per Round", fontweight='bold', fontsize=16)
        plt.xlabel("Communication Round", fontsize=14)
        plt.ylabel("Accuracy", fontsize=14)
        plt.ylim(0, 1.05) # Accuracy is 0 to 1
        plt.xticks(rounds_acc)
        plt.tight_layout()
        plt.savefig("ppt_outputs/fl_accuracy_graph.png", dpi=300)
        plt.close()

    print("[+] Success! Check the 'ppt_outputs' folder for your high-res graphs.")

# CLIENT LOGIC
def run_client(data_path):
    time.sleep(3) 
    
    X, y, num_classes = load_and_preprocess(data_path)
    input_shape = (X.shape[1], X.shape[2])
    model = create_model(input_shape, num_classes)
    
    client = IDSClient(model, X, y)
    
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)

# MAIN EXECUTION
if __name__ == "__main__":
    client_files = ["data/client1.csv", "data/client2.csv"]
    processes = []

    try:
        # 1. Start clients in the background
        for cf in client_files:
            p = multiprocessing.Process(target=run_client, args=(cf,))
            p.start()
            processes.append(p)

        # 2. Start the server in the MAIN process
        print("[+] Starting FL Server...")
        
        history = start_fl_server(5) 
        
        if history is not None:
            generate_ppt_graphs(history)
        else:
            print("[-] Warning: The server did not return a History object. Cannot plot.")

    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        # 4. Clean up background processes
        for p in processes:
            p.terminate()
            p.join()
        print("[+] System shut down successfully.")