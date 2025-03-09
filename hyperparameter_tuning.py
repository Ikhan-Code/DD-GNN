import itertools
import torch
import numpy as np
import random
from dataset_loader import load_dataset
from model import GraphSAGE
from train_utils import train, test

# Set random seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Hyperparameter search space
hidden_dims = [64, 128, 256]
dropouts = [0.2, 0.5]
learning_rates = [0.001, 0.01]

def grid_search(dataset_name, runs=3):
    dataset = load_dataset(dataset_name)
    data = dataset[0]
    
    best_params = None
    best_acc = 0.0
    
    for hidden_dim, dropout, lr in itertools.product(hidden_dims, dropouts, learning_rates):
        print(f"Testing: hidden_dim={hidden_dim}, dropout={dropout}, lr={lr}")
        
        accuracies = []
        for run in range(runs):
            set_seed(run)
            model = GraphSAGE(data.x.shape[1], hidden_dim, dataset.num_classes, 2, dropout)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            
            for epoch in range(200):
                loss = train(model, data, optimizer)
            
            _, val_acc, test_acc = test(model, data)    
            accuracies.append(test_acc)

        
        if test_acc > best_acc:
            best_acc = test_acc
            best_params = (hidden_dim, dropout, lr)
    
    print(f"Best hyperparameters: hidden_dim={best_params[0]}, dropout={best_params[1]}, lr={best_params[2]}")
    return best_params

# Run grid search on all datasets
for dataset in ["Cora", "CiteSeer", "PubMed"]:
    print(f"\nRunning hyperparameter tuning for {dataset}")
    best_hyperparams = grid_search(dataset)
