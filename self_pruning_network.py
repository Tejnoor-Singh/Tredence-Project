import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import matplotlib.pyplot as plt
import math
from tqdm import tqdm

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight and bias
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Gate scores tensor, initialized appropriately
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        # Kaiming uniform initialization for weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            
        # Initialize gate_scores such that gates start near 1 (e.g. sigmoid(2.0) ~ 0.88)
        nn.init.constant_(self.gate_scores, 2.0)

    def forward(self, x):
        # Apply sigmoid to gate_scores to constrain between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # Element-wise multiplication to prune weights
        pruned_weights = self.weight * gates
        
        # Standard linear operation with pruned weights
        return F.linear(x, pruned_weights, self.bias)

class PrunableNet(nn.Module):
    def __init__(self):
        super(PrunableNet, self).__init__()
        self.flatten = nn.Flatten()
        # Input size: 3 channels * 32x32 image size
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def calculate_sparsity_loss(model):
    """Calculates the L1 norm of all gate values across PrunableLinear layers."""
    sparsity_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            sparsity_loss += torch.sum(gates)
    return sparsity_loss

def calculate_sparsity_level(model, threshold=1e-2):
    """Calculates the percentage of gates whose value is below the threshold."""
    total_weights = 0
    pruned_weights = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                pruned_weights += torch.sum(gates < threshold).item()
                total_weights += gates.numel()
                
    if total_weights == 0:
        return 0.0
    return (pruned_weights / total_weights) * 100.0

def get_dataloaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return trainloader, testloader

def train_and_evaluate(lmbda, epochs=10, device='cpu'):
    print(f"\n{'='*40}")
    print(f"Training with Lambda = {lmbda}")
    print(f"{'='*40}")
    
    trainloader, testloader = get_dataloaders()
    model = PrunableNet().to(device)
    criterion = nn.CrossEntropyLoss()
    gate_params = []
    other_params = []
    for name, param in model.named_parameters():
        if 'gate_scores' in name:
            gate_params.append(param)
        else:
            other_params.append(param)
            
    optimizer = optim.Adam([
        {'params': other_params, 'lr': 0.001},
        {'params': gate_params, 'lr': 0.1}
    ])
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        # Using tqdm for progress tracking
        pbar = tqdm(trainloader, desc=f"Epoch {epoch+1}/{epochs}")
        for data in pbar:
            inputs, labels = data[0].to(device), data[1].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            cls_loss = criterion(outputs, labels)
            sparsity_loss = calculate_sparsity_loss(model)
            
            total_loss = cls_loss + lmbda * sparsity_loss
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            pbar.set_postfix({'loss': running_loss / (pbar.n + 1)})
            
    # Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    sparsity_level = calculate_sparsity_level(model)
    print(f"Test Accuracy: {accuracy:.2f}% | Sparsity Level: {sparsity_level:.2f}%")
    
    return model, accuracy, sparsity_level

if __name__ == '__main__':
    # Determine the best available device
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
        
    print(f"Using device: {device}")
    
    # Test different lambdas to show the trade-off
    lambdas = [0.0, 0.0001, 0.001]
    epochs = 3
    
    results = []
    best_model = None
    
    for lmbda in lambdas:
        model, acc, sparsity = train_and_evaluate(lmbda, epochs=epochs, device=device)
        results.append((lmbda, acc, sparsity))
        
        # We save the model from the highest lambda to show pruning distribution
        if lmbda == lambdas[-1]:
            best_model = model

    # Print markdown-friendly results table
    print("\n### Results Summary")
    print("| Lambda | Test Accuracy (%) | Sparsity Level (%) |")
    print("|---|---|---|")
    for res in results:
        print(f"| {res[0]} | {res[1]:.2f} | {res[2]:.2f} |")
        
    # Generate and save the plot for the gate value distribution
    if best_model is not None:
        all_gates = []
        with torch.no_grad():
            for module in best_model.modules():
                if isinstance(module, PrunableLinear):
                    gates = torch.sigmoid(module.gate_scores).cpu().numpy().flatten()
                    all_gates.extend(gates)
                    
        plt.figure(figsize=(10, 6))
        plt.hist(all_gates, bins=50, alpha=0.7, color='teal')
        plt.title(f'Distribution of Final Gate Values (Lambda = {lambdas[-1]})')
        plt.xlabel('Gate Value (0 = Pruned, 1 = Kept)')
        plt.ylabel('Frequency (Log Scale)')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = 'gate_distribution.png'
        plt.savefig(plot_path)
        print(f"\nSaved gate distribution plot to '{plot_path}'")
