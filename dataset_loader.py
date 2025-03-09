import torch
from torch_geometric.datasets import Planetoid

def load_dataset(name):
    """
    Load a Planetoid dataset (Cora, CiteSeer, or PubMed).
    """
    if name not in ["Cora", "CiteSeer", "PubMed"]:
        raise ValueError("Dataset must be one of: Cora, CiteSeer, or PubMed.")
    
    dataset = Planetoid(root=f"data/{name}", name=name)
    return dataset
    
def split_data_masks(data):
    data.train_mask.fill_(False)
    data.train_mask[:data.num_nodes - 1000] = 1
    data.val_mask.fill_(False)
    data.val_mask[data.num_nodes - 1000:data.num_nodes - 500] = 1
    data.test_mask.fill_(False)
    data.test_mask[data.num_nodes - 500:] = 1
    return data