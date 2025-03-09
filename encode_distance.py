import os
import torch
import numpy as np
import random
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from collections import Counter


def encode_distance(data, dataset_name, num_random_nodes=128, folder="distances", strategic=False, seed=72):
    data_clone = data.clone()
    num_nodes = data_clone.num_nodes

    if not os.path.exists(folder):
        os.makedirs(folder)

    distance_file = os.path.join(
        folder, f"distances_{dataset_name}_{'strategic' if strategic else 'random'}_{num_random_nodes}_{seed}.pt"
    )

    if os.path.exists(distance_file):
        print(f"Loading precomputed distances from {distance_file}")
        distance_features = torch.load(distance_file)
    else:
        print(f"Calculating distances for {dataset_name} with {num_random_nodes} nodes")
        adj_matrix = csr_matrix((np.ones(data_clone.edge_index.shape[1]),
                                 (data_clone.edge_index[0], data_clone.edge_index[1])),
                                shape=(num_nodes, num_nodes))

        if strategic:
            class_counts = Counter(data_clone.y.tolist())
            num_classes = len(class_counts)
            nodes_per_class = {cls: num_random_nodes // num_classes for cls in class_counts.keys()}
            source_nodes = []

            for cls, count in nodes_per_class.items():
                class_nodes = np.where(data_clone.y.numpy() == cls)[0]
                sampled_nodes = np.random.choice(class_nodes, size=min(count, len(class_nodes)), replace=False)
                source_nodes.extend(sampled_nodes)

            source_nodes = np.array(source_nodes[:num_random_nodes])
        else:
            source_nodes = np.random.choice(data_clone.num_nodes, size=num_random_nodes, replace=False)

        distances = shortest_path(adj_matrix, directed=False, return_predecessors=False)
        distance_features = distances[source_nodes]

        distance_features[distance_features == np.inf] = np.nan
        distance_features[np.isnan(distance_features)] = 0
        min_val, max_val = np.nanmin(distance_features), np.nanmax(distance_features)
        distance_features = torch.tensor((distance_features - min_val) / (max_val - min_val), dtype=torch.float32)

        torch.save(distance_features, distance_file)

    data_clone.x = torch.cat([data_clone.x, distance_features.t()], dim=1)
    return data_clone
