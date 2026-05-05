import pandas as pd
import numpy as np
import os

def partition_dataset(input_csv, num_clients=2, output_dir='data/'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Loading {input_csv}...")
    df = pd.read_csv(input_csv)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    rows_per_client = len(df) // num_clients

    for i in range(num_clients):
        start_idx = i * rows_per_client
        end_idx = (i + 1) * rows_per_client if i != num_clients - 1 else len(df)
        
        client_df = df.iloc[start_idx:end_idx]
        output_file = os.path.join(output_dir, f'client{i+1}.csv')
        client_df.to_csv(output_file, index=False)
        print(f"Created {output_file} with {len(client_df)} rows.")

if __name__ == "__main__":
    partition_dataset('data/TON_IoT.csv', num_clients=2)