import os
import torch
import copy
import numpy as np
import random
import argparse
from tqdm import tqdm
from dataset_loader import load_dataset, split_data_masks
from model import GraphSAGE
from encode_distance import encode_distance
from train import train, testAcc, set_seed
# Parse command-line arguments
parser = argparse.ArgumentParser(description="GraphSAGE Experiment Runner")
parser.add_argument("--dataset", type=str, default="Cora", choices=["Cora", "CiteSeer", "PubMed"], help="Dataset to use")
parser.add_argument("--runs", type=int, default=5, help="Number of runs for each experiment")
parser.add_argument("--num_nodes", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512], help="List of node values to test")
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 72, 123, 999, 1234,2025], help="List of seed values to test")
parser.add_argument("--strategy", action="store_true", help="Use strategic node selection (default: False)")
parser.add_argument("--split", action="store_const", const="Complete", default="Public", help="Use type of split (default: Public)")
parser.add_argument("--over", action="store_const", const="Oversmoothening", default="Twolayer", help="Use type of split (default: Public)")
parser.add_argument("--hyper", action="store_const", const="Tuned", default="Final", help="Use type of experiment (default: Final)")
parser.add_argument("--num_layer", type=int, default=2, help="Number of layers in GraphSAGE model")
# First, parse the dataset argument to get the chosen dataset
temp_args, _ = parser.parse_known_args()

# Define fixed hyperparameters based on dataset
hyperparams = {
    "Cora": {"hidden_dim": 128, "dropout": 0.5, "lr": 0.001, "weight_decay": 0.005},
    "CiteSeer": {"hidden_dim": 256, "dropout": 0.2, "lr": 0.001, "weight_decay": 0.005},
    "PubMed": {"hidden_dim": 128, "dropout": 0.2, "lr": 0.01, "weight_decay": 0.0001}
}

# Get defaults based on the chosen dataset
dataset_defaults = hyperparams[temp_args.dataset]

# Add hyperparameter arguments with dataset defaults
parser.add_argument("--hidden_dim", type=int, default=dataset_defaults["hidden_dim"], help="Hidden layer dimension")
parser.add_argument("--dropout", type=float, default=dataset_defaults["dropout"], help="Dropout rate")
parser.add_argument("--lr", type=float, default=dataset_defaults["lr"], help="Learning rate")
parser.add_argument("--weight_decay", type=float, default=dataset_defaults["weight_decay"], help="Weight decay")

# Parse final arguments
args = parser.parse_args()



# Load dataset
dataset = load_dataset(args.dataset)
data = dataset[0]


# Results file
results_file = f"experiment_results_{args.hyper}_{args.over}.txt"
file_exists = os.path.exists(results_file)

# Open file and write header if it doesn't exist
with open(results_file, "a") as f:
    if not file_exists:
        f.write("Dataset, Seed, Strategy, Nodes, Layers, Mean Acc, Std Acc, Split\n")
    

    for seed in args.seeds:
        set_seed(seed)

        for num_nodes in args.num_nodes:
            data_clone = encode_distance(data, args.dataset, num_random_nodes=num_nodes, strategic=args.strategy, seed=seed)
            if args.split =="Complete":
                data_clone = split_data_masks(data_clone)

            best_test_accuracies = []
            print(f"\nRunning experiment: Dataset={args.dataset}, Seed={seed}, Nodes={num_nodes}, Strategy={args.strategy}, Layers ={args.num_layer}, Split ={args.split}")
            hidden_dim, dropout, lr, weight_decay = args.hidden_dim, args.dropout, args.lr, args.weight_decay
            for run in range(args.runs):

                model = GraphSAGE(data_clone.x.shape[1], hidden_dim, dataset.num_classes, args.num_layer, dropout)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay= weight_decay)

                progress_bar = tqdm(range(200), desc=f"Training {args.dataset} | Nodes={num_nodes} | Run {run+1}/{args.runs}", position=0, leave=True)
                best_val_acc = 0.0  
                best_test_acc = 0.0
                best_model_state = None  

                for epoch in progress_bar:
                    loss = train(model, data_clone, optimizer)
                    train_acc, val_acc, test_acc = testAcc(model, data_clone)

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_test_acc = test_acc
                        best_model_state = copy.deepcopy(model.state_dict())

                    progress_bar.set_postfix({
                        "Loss": f"{loss:.4f}",
                        "Val Acc": f"{val_acc:.4f}",
                        "Test Acc": f"{test_acc:.4f}"
                    })


                # Restore best model before final testing
                if best_model_state:
                    model.load_state_dict(best_model_state)
                    model.eval()
                    _, final_val_acc, final_test_acc = testAcc(model, data_clone)
                    print(f"Best model results with Val acc: {final_val_acc:.4f}, Test acc: {final_test_acc:.4f}")

                
                best_test_accuracies.append(final_test_acc)

            mean_best_test_acc = np.mean(best_test_accuracies)
            std_best_test_acc = np.std(best_test_accuracies)

            print(f"Mean Best Test Accuracy: {mean_best_test_acc:.4f} ± {std_best_test_acc:.4f}")

            # Save results
            f.write(f"{args.dataset}, {seed}, {args.strategy}, {num_nodes}, {args.num_layer}, {mean_best_test_acc:.4f}, {std_best_test_acc:.4f}, {args.split}\n")

print(f"Results saved to {results_file}")