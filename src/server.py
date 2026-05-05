import flwr as fl
from typing import List, Tuple, Dict, Optional
from flwr.common import Metrics

def aggregate_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    accuracies = [m[1]["accuracy"] * m[0] for m in metrics]
    examples = [m[0] for m in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}

def start_fl_server(num_rounds=5):
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=2,
        min_available_clients=2,
        evaluate_metrics_aggregation_fn=aggregate_metrics,
    )

    # 1. Capture the output in the 'history' variable
    history = fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
    
    # 2. Return it so our graph generator can use it!
    return history