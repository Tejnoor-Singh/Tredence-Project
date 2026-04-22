# Self-Pruning Neural Network Case Study

This project is a solution to the Tredence Analytics AI Engineer Case Study. It implements a self-pruning neural network in PyTorch that dynamically identifies and removes its own weakest connections during the training process.

## Project Overview

In standard pruning techniques, connections are removed *after* training based on weight magnitude. This project takes a dynamic approach: 
- **`PrunableLinear` Layer**: We replace standard linear layers with a custom module. Each weight in this module is paired with a learnable `gate_scores` parameter.
- **Learnable Gates**: These scores are passed through a Sigmoid activation function to create "gates" (values between 0 and 1). The actual weights used in the forward pass are the element-wise product of the base weights and these gates.
- **Sparsity Regularization Loss**: To force the network to prune itself, we add an **L1 Penalty** on the gate values to the standard cross-entropy loss. The optimizer is thereby motivated to drive as many gates to $0$ as possible without sacrificing classification accuracy.
- **Trade-off Analysis**: The strength of the pruning is controlled by a hyperparameter, $\lambda$ (Lambda). A higher $\lambda$ forces more aggressive pruning at the cost of accuracy. 

## Project Structure

- `self_pruning_network.py`: The core Python script containing the custom PyTorch modules (`PrunableLinear`, `PrunableNet`), the training loop with the custom sparsity loss, and the evaluation metrics.
- `report.md`: A detailed report analyzing the L1 penalty, comparing results for different $\lambda$ values, and evaluating the sparsity-vs-accuracy trade-off.
- `gate_distribution.png`: A histogram generated after training, visualizing the distribution of the final gate values (showing the spike at 0 for pruned connections).

## Prerequisites

- Python 3.8+
- macOS (Supports MPS acceleration) or Linux/Windows (CPU/CUDA)

## Setup Instructions

1. **Navigate to the project directory**:
   Ensure you are in the root directory where the files are located.

2. **Create a virtual environment** (Recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install the required dependencies**:
   ```bash
   pip install torch torchvision matplotlib tqdm
   ```

## How to Run

To train the models and generate the report data and plots, simply run the main script:

```bash
python self_pruning_network.py
```

### What the script does:
1. Automatically detects the best available hardware accelerator (MPS for Mac, CUDA for NVIDIA, or CPU).
2. Downloads the **CIFAR-10** dataset to a local `./data` folder.
3. Trains three separate models for 3 epochs using different values of $\lambda$ (`0.0`, `0.0001`, `0.001`). *Note: Different learning rates are applied to the base weights and gate scores to accelerate the pruning demonstration.*
4. Evaluates and prints the Test Accuracy and Sparsity Level for each $\lambda$ to the console.
5. Generates and saves a histogram (`gate_distribution.png`) visualizing the gate values of the most aggressively pruned model.

## Expected Output

You will see progress bars for the training epochs, followed by a final results summary in the console that resembles the following trade-off:

```text
### Results Summary
| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|---|---|---|
| 0.0 | 53.83 | 0.03 |
| 0.0001 | 36.08 | 99.93 |
| 0.001 | 10.00 | 100.00 |
```
*(Actual numbers may vary slightly due to random initialization)*
