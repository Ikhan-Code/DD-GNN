#!/bin/bash



# Define datasets, layers, and their corresponding settings
declare -A settings
settings["Cora,Public,False"]="999 64"
settings["Cora,Public,True"]="1234 128"
settings["Cora,Complete,False"]="0 32"
settings["Cora,Complete,True"]="42 64"
settings["CiteSeer,Public,False"]="2025 16"
settings["CiteSeer,Public,True"]="1234 16"
settings["CiteSeer,Complete,False"]="42 64"
settings["CiteSeer,Complete,True"]="42 128"
settings["PubMed,Public,False"]="72 512"
settings["PubMed,Public,True"]="2025 512"
settings["PubMed,Complete,False"]="72 16"
settings["PubMed,Complete,True"]="123 16"

# Define layers to experiment with
layers=(2 3 4 5)

# Loop through dataset settings
for key in "${!settings[@]}"; do
    IFS=',' read -r dataset split strategy <<< "$key"
    IFS=' ' read -r seed num_nodes <<< "${settings[$key]}"

    for num_layer in "${layers[@]}"; do
        echo "Running experiment: Dataset=${dataset}, Split=${split}, Strategy=${strategy}, Layers=${num_layer}, Seed=${seed}, Nodes=${num_nodes}"

        # Construct command
        cmd="python main.py \
            --dataset $dataset \
            --runs 5 \
            --num_nodes $num_nodes \
            --seeds $seed \
            --num_layer $num_layer \
	    --over"


        # Add "--split" only if it's "Complete" (since it's a store_const flag)
        if [[ "$split" == "Complete" ]]; then
            cmd="$cmd --split"
        fi

        # Add "--strategy" only if it's "True" (since it's a store_true flag)
        if [[ "$strategy" == "True" ]]; then
            cmd="$cmd --strategy"
        fi

        # Run the command
        eval "$cmd"
    done
done

echo "All experiments completed!"

read -p "Press Enter to exit..."
