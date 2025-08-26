import json
import matplotlib.pyplot as plt

filenames = [
    'mnist_batch128_mid100_losses.json',
    'mnist_batch128_mid100_use_planar_flow_losses.json'
]

for file in filenames:
    with open(file, 'r') as f:
        data = json.load(f)
        label = "Flow-VAE" if data["use_flow"] else "Vanilla VAE"
        plt.plot(data["test"], label=f'{label} (Test)')

plt.title("Test ELBO Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("comparison_test_loss.png")
plt.show()