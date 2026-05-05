import multiprocessing
import time
from src.server import start_fl_server
from src.client import IDSClient
from src.preprocess import load_and_preprocess
from src.model import create_model
import flwr as fl

def run_client(data_path):
    # 1. Load data and get the class count
    X, y, num_classes = load_and_preprocess(data_path)
    
    # 2. Create the model with the correct output size
    input_shape = (X.shape[1], X.shape[2])
    model = create_model(input_shape, num_classes)
    
    # 3. Start client
    client = IDSClient(model, X, y)
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)

if __name__ == "__main__":
    # Start the server in a separate process
    server_process = multiprocessing.Process(target=start_fl_server, args=(5,))
    server_process.start()
    
    time.sleep(2)  # Give the server time to boot
    
    # Start two clients simulating two IIoT nodes
    client_files = ["data/client1.csv", "data/client2.csv"]
    
    processes = []
    for cf in client_files:
        p = multiprocessing.Process(target=run_client, args=(cf,))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
        
    server_process.terminate()