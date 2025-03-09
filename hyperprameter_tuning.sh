#!/bin/bash

# Define datasets, learning rates, hidden dimensions, and dropout values
datasets=("PubMed" "Cora" "CiteSeer")
lr_values=(0.01 0.001)
hidden_dims=(64 128 256)
dropout_values=(0.2 0.5)

# Single run per experiment
runs=1

# Loop through all combinations of datasets and hyperparameters
for dataset in "${datasets[@]}"; do
    for lr in "${lr_values[@]}"; do
        for hidden_dim in "${hidden_dims[@]}"; do
            for dropout in "${dropout_values[@]}"; do
                echo "Running experiment with Dataset=$dataset, LR=$lr, Hidden Dim=$hidden_dim, Dropout=$dropout"
                python main.py --dataset $dataset --lr $lr --hidden_dim $hidden_dim --dropout $dropout --runs $runs --hyper
            done
        done
    done
done


echo "Hyperparameter tuning has been completed."

read -p "Press Enter to exit..."