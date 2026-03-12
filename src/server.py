import flwr as fl
from typing import List, Tuple, Dict, Optional
from flwr.common import Metrics

# Define how to aggregate metrics (like accuracy) from all clients
def aggregate_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # Multiply accuracy of each client by number of examples it has
    accuracies = [m[1]["accuracy"] * m[0] for m in metrics]
    examples = [m[0] for m in metrics]
    # Return weighted average
    return {"accuracy": sum(accuracies) / sum(examples)}

def start_fl_server(num_rounds=5):
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=2,
        min_available_clients=2,
        evaluate_metrics_aggregation_fn=aggregate_metrics, # <-- Add this line
    )

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )