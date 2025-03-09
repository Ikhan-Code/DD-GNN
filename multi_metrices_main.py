import os
import torch
import copy
import numpy as np
import random
import argparse
from tqdm import tqdm
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from dataset_loader import load_dataset, split_data_masks
from model import GraphSAGE
from encode_distance import encode_distance
from train import train, set_seed, test, validate, compute_mean_std

# Parse command-line arguments
parser = argparse.ArgumentParser(description="GraphSAGE Experiment Runner")
parser.add_argument("--dataset", type=str, default="Cora", choices=["Cora", "CiteSeer", "PubMed"], help="Dataset to use")
parser.add_argument("--runs", type=int, default=5, help="Number of runs for each experiment")
parser.add_argument("--num_nodes", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512], help="List of node values to test")
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 72, 123, 999, 1234, 2025], help="List of seed values to test")
parser.add_argument("--strategy", action="store_true", help="Use strategic node selection (default: False)")
parser.add_argument("--split", action="store_const", const="Complete", default="Public", help="Use type of split (default: Public)")
parser.add_argument("--num_layer", type=int, default=2, help="Number of layers in GraphSAGE model")

# First, parse dataset argument to get chosen dataset
temp_args, _ = parser.parse_known_args()

# Define fixed hyperparameters based on dataset
hyperparams = {
    "Cora": {"hidden_dim": 128, "dropout": 0.5, "lr": 0.001, "weight_decay": 0.005},
    "CiteSeer": {"hidden_dim": 256, "dropout": 0.2, "lr": 0.001, "weight_decay": 0.005},
    "PubMed": {"hidden_dim": 128, "dropout": 0.2, "lr": 0.01, "weight_decay": 0.0001}
}

dataset_defaults = hyperparams[temp_args.dataset]

parser.add_argument("--hidden_dim", type=int, default=dataset_defaults["hidden_dim"], help="Hidden layer dimension")
parser.add_argument("--dropout", type=float, default=dataset_defaults["dropout"], help="Dropout rate")
parser.add_argument("--lr", type=float, default=dataset_defaults["lr"], help="Learning rate")
parser.add_argument("--weight_decay", type=float, default=dataset_defaults["weight_decay"], help="Weight decay")

args = parser.parse_args()

# Load dataset
dataset = load_dataset(args.dataset)
data = dataset[0]

# Results file
results_file = "experiment_results_multi_run.txt"
file_exists = os.path.exists(results_file)

# Open file and write header if it doesn't exist
with open(results_file, "a") as f:
    if not file_exists:
        f.write("Dataset, Seed, Strategy, Nodes, Mean Acc, Std Acc, Mean F1, Std F1, Mean Precision, Std Precision, Mean Recall, Std Recall, Mean ROC AUC, Std ROC AUC, Split\n")
    
    for seed in args.seeds:
        set_seed(seed)

        for num_nodes in args.num_nodes:
            data_clone = encode_distance(data, args.dataset, num_random_nodes=num_nodes, strategic=args.strategy, seed=seed)
            if args.split == "Complete":
                print("Data split is the Complete split")
                data_clone = split_data_masks(data_clone)
            else:
                print("Data split is the Public data split")

            test_results = []

            print(f"\nRunning experiment: Dataset={args.dataset}, Seed={seed}, Nodes={num_nodes}, Strategy={args.strategy}")
            hidden_dim, dropout, lr, weight_decay = args.hidden_dim, args.dropout, args.lr, args.weight_decay

            for run in range(args.runs):
                model = GraphSAGE(data_clone.x.shape[1], hidden_dim, dataset.num_classes, args.num_layer, dropout)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

                progress_bar = tqdm(range(200), desc=f"Training {args.dataset} | Nodes={num_nodes} | Run {run+1}/{args.runs}", position=0, leave=True)
                best_val_acc = 0.0  
                best_test_acc = 0.0
                best_model_state = None  

                for epoch in progress_bar:
                    loss = train(model, data_clone, optimizer)
                    val_acc = validate(model, data_clone)

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_model_state = copy.deepcopy(model.state_dict())

                    progress_bar.set_postfix({
                        "Loss": f"{loss:.4f}",
                        "Val Acc": f"{val_acc:.4f}"
                    })

                if best_model_state:
                    model.load_state_dict(best_model_state)
                    model.eval()
                    results = test(model,data_clone)
                    print(f"Best model results with Test acc: {results['accuracy']:.4f}")
                test_results.append(results)

            mean_std_metrics = compute_mean_std(test_results)
            print(f"\nAccuracy for Nodes={num_nodes}, Seed={seed}, and Dataset = {dataset} for Selecting node {args.strategy}:")
            print(f"Mean Accuracy: {mean_std_metrics['mean_accuracy']:.4f}, Standard Deviation: {mean_std_metrics['std_accuracy']:.4f}")

            f.write(f"{args.dataset}, {seed}, {args.strategy}, {num_nodes}, "
                    f"{mean_std_metrics['mean_accuracy']:.4f}, {mean_std_metrics['std_accuracy']:.4f}, "
                    f"{mean_std_metrics['mean_f1_score']:.4f}, {mean_std_metrics['std_f1_score']:.4f}, "
                    f"{mean_std_metrics['mean_precision']:.4f}, {mean_std_metrics['std_precision']:.4f}, "
                    f"{mean_std_metrics['mean_recall']:.4f}, {mean_std_metrics['std_recall']:.4f}, "
                    f"{mean_std_metrics['mean_roc_auc']:.4f}, {mean_std_metrics['std_roc_auc']:.4f}, {args.split}\n")

print(f"Results saved to {results_file}")
