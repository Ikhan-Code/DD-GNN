import torch.nn.functional as F
import torch
import random
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

# Set random seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Train function
def train(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

# Test function
@torch.no_grad()
def testAcc(model, data):
    model.eval()
    logits = model(data.x, data.edge_index)
    accs = []
    for mask in ['train_mask', 'val_mask', 'test_mask']:
        pred = logits[data[mask]].argmax(dim=1)
        acc = (pred == data.y[data[mask]]).sum().item() / data[mask].sum().item()
        accs.append(acc)
    return accs

# Validation function
@torch.no_grad()
def validate(model, data):
    model.eval()
    logits = model(data.x, data.edge_index)
    mask = data.val_mask.nonzero(as_tuple=True)[0]
    pred = logits[mask].argmax(dim=1).cpu().numpy()
    true_labels = data.y[mask].cpu().numpy()
    return (pred == true_labels).sum() / len(true_labels)  # Accuracy


# Test function with detailed metrics
@torch.no_grad()
def test(model, data):
    model.eval()
    logits = model(data.x, data.edge_index)
    
    mask = data.test_mask.nonzero(as_tuple=True)[0]
    pred = logits[mask].argmax(dim=1).cpu().numpy()
    true_labels = data.y[mask].cpu().numpy()
    
    acc = (pred == true_labels).sum() / len(true_labels)
    f1 = f1_score(true_labels, pred, average='weighted')
    precision = precision_score(true_labels, pred, average='weighted')
    recall = recall_score(true_labels, pred, average='weighted')
    
    try:
        roc_auc = roc_auc_score(true_labels, torch.nn.functional.softmax(logits[mask], dim=1).detach().cpu().numpy(), multi_class='ovr')
    except ValueError:
        roc_auc = None  

    results = {
        'accuracy': acc,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'roc_auc': roc_auc
    }
    
    return results

# Function to compute mean and standard deviation of test metrics
def compute_mean_std(results_list):
    metrics = ['accuracy', 'f1_score', 'precision', 'recall', 'roc_auc']
    summary = {}

    for metric in metrics:
        values = [res[metric] for res in results_list if res[metric] is not None]
        summary[f'mean_{metric}'] = np.mean(values) if values else None
        summary[f'std_{metric}'] = np.std(values) if values else None

    return summary