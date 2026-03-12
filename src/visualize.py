import matplotlib.pyplot as plt

def plot_results(rounds, losses, accuracies):
    plt.figure(figsize=(12, 5))

    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(rounds, accuracies, marker='o', color='green', label='Global Accuracy')
    plt.title('Federated Learning Accuracy per Round')
    plt.xlabel('Round')
    plt.ylabel('Accuracy')
    plt.grid(True)

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(rounds, losses, marker='o', color='red', label='Global Loss')
    plt.title('Federated Learning Loss per Round')
    plt.xlabel('Round')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('results/final_metrics.png')
    plt.show()

# Data from your terminal logs:
rounds = [1, 2, 3, 4, 5]
losses = [0.177, 0.186, 0.224, 0.260, 0.324]
accuracies = [0.933, 0.933, 0.918, 0.899, 0.913]

if __name__ == "__main__":
    plot_results(rounds, losses, accuracies)