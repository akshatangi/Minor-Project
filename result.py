import matplotlib.pyplot as plt

# Data directly from your successful multi-class run:
rounds = [1, 2, 3, 4, 5]
losses = [0.866, 0.659, 0.658, 0.629, 0.648]
accuracies = [0.654, 0.748, 0.718, 0.753, 0.743]

def create_plots():
    plt.figure(figsize=(12, 5))

    # Subplot 1: Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(rounds, accuracies, marker='o', linestyle='-', color='b', label='Accuracy')
    plt.title('Federated Learning: Global Accuracy')
    plt.xlabel('Communication Round')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()

    # Subplot 2: Loss
    plt.subplot(1, 2, 2)
    plt.plot(rounds, losses, marker='s', linestyle='--', color='r', label='Loss')
    plt.title('Federated Learning: Global Loss')
    plt.xlabel('Communication Round')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('federated_results.png')
    print("Graph saved as 'federated_results.png'")
    plt.show()

if __name__ == "__main__":
    create_plots()