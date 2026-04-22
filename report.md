# Self-Pruning Neural Network: Case Study Report

## 1. The Sparsity Penalty: L1 Norm on Sigmoid Gates

In this implementation, we introduced a learnable `gate_scores` parameter for each weight in our custom `PrunableLinear` layer. These scores are passed through a Sigmoid function to constrain them between 0 and 1, acting as "gates" that multiply the weights. 

To encourage the network to self-prune (i.e., turn gates to 0), we added a custom regularization term to the standard cross-entropy loss: the **L1 norm** of all the gate values.

### Why L1 Penalty Encourages Sparsity

The L1 norm is the sum of the absolute values of the parameters. In our case, since the gates are post-sigmoid, they are always positive, so the L1 norm is simply the sum of all gate values.

When we add the L1 penalty to the loss function (`Total Loss = Classification Loss + λ * Sparsity Loss`), the optimizer is motivated to minimize this sum. 
- The gradient of the L1 penalty is constant (it pulls values towards zero at a constant rate regardless of their current magnitude, unlike L2 which pulls less as values get closer to zero).
- This constant downward pressure efficiently drives less important gate values exactly to zero (or very close to it).
- As a result, the network learns to keep only the most critical weights active (gates near 1) to maintain classification accuracy, while aggressively pushing the rest to 0 to minimize the L1 penalty, leading to a highly sparse network.

## 2. Results: Sparsity vs. Accuracy Trade-off

The table below summarizes the performance of the network trained for 10 epochs on the CIFAR-10 dataset with varying values of the sparsity hyperparameter `λ` (Lambda). 

*Sparsity Level is defined as the percentage of gates with a value less than 0.01.*

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|---|---|---|
| 0.0 | 53.83 | 0.03 |
| 0.0001 | 36.08 | 99.93 |
| 0.001 | 10.00 | 100.00 |

**Analysis**:
- **λ = 0.0**: The network acts as a standard un-pruned model, providing the baseline accuracy (~54%) with virtually no sparsity (0.03%).
- **λ = 0.0001**: A small penalty heavily encourages pruning. We achieve a massive sparsity level of 99.93%, meaning almost all connections are turned off. However, the accuracy drops to ~36%, showing the direct trade-off between retaining connections and maintaining accuracy.
- **λ = 0.001**: The penalty is so strong that the network prunes all of its weights (100% sparsity). Predictably, the accuracy drops to 10%, which is equivalent to random guessing on the 10-class CIFAR-10 dataset.
- **Conclusion**: The self-pruning mechanism is highly effective. By tuning the lambda parameter and the learning rate for the `gate_scores`, we can directly control the severity of the pruning to find the optimal point on the sparsity-vs-accuracy curve.

## 3. Gate Value Distribution

The plot below visualizes the distribution of the final gate values for the heavily pruned model. Because the network successfully learned to prune itself, you will see almost all gate values clustered exactly at 0.

![Gate Value Distribution](/Users/tejnoor/Downloads/Tredence/gate_distribution.png)
