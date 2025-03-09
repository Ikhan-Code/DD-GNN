# DD-GNN (Distance-Driven GNN) Experiment

This repository contains the implementation of Distance-Driven Graph Neural Networks (DD-GNN) based on GraphSAGE. The provided scripts allow for running experiments on node classification tasks using benchmark datasets.

## Installation

### Prerequisites
Ensure you have the following dependencies installed:
- Python 3.x
- PyTorch
- NumPy
- SciPy
- Scikit-learn
- tqdm
- torch_geometric

### Setup
Clone the repository and install dependencies:
```bash
# Clone the DD-GNN
git clone https://github.com/Ikhan-Code/DD-GNN
cd DD-GNN

# Install required dependencies
pip install -r requirements.txt
```

## Running the Experiment

After setting up the environment, you can execute the experiment by running:
```bash
bash final_5run_experiment.sh
```
This script will automatically execute five runs of the model and store the results in a text file.

## Repository Structure
```
.
├── dataset_loader.py  # Loads datasets and splits data
├── model.py           # GraphSAGE model implementation
├── encode_distance.py # Distance-based feature encoding
├── train.py           # Training, validation, and testing functions
├── final_5run_experiment.sh  # Script to run 5 experiments
├── experiment_results_multi_run.txt        # Stores the final experiment results
├── README.md          # This file
```

## Output
After running the experiment, results will be stored in `experiment_results_multi_run.txt` in the same repository. The file contains the performance metrics for each run, including accuracy, F1-score, precision, recall, and ROC-AUC.

## Reproducibility
To ensure reproducibility, the script may set a fixed random seed before running the experiment:
```python
set_seed(42) #Any number that works well on experiment 
```
This ensures that results remain consistent across multiple runs.

## Citation
If you use this code in your research, please cite the appropriate sources related to Distance-Driven Graph Neural Networks and GraphSAGE.

---
For any issues or questions, feel free to raise an issue in the repository.

