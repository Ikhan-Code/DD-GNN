#!/bin/bash
echo "Running multiple DDGNN experiments..."

echo "Running All 5 run experiments for CORA"

#Run different configurations For CORA
echo "Running the DDGNN-Random for 5 runs on CORA Public Split"
python multi_metrices_main.py --dataset Cora --seeds 999 --num_nodes 64  --runs 5 --weight_decay 0.005


echo "Running the DDGNN-Strategic for 5 runs on CORA Public Split"
python multi_metrices_main.py --dataset Cora --seeds 1234 --num_nodes 128 --runs 5 --strategy --weight_decay 0.005



echo "Running the DDGNN-Random for 5 runs on CORA Complete Split"
python multi_metrices_main.py --dataset Cora --seeds 0 --num_nodes 32  --runs 5 --split --weight_decay 0.005



echo "Running the DDGNN-Strategic for 5 runs on CORA Complete Split"
python multi_metrices_main.py --dataset Cora --seeds 42 --num_nodes 64 --runs 5 --strategy --split --weight_decay 0.005

echo "Running All 5 run experiments for CiteSeer"

#Run different configurations For CiteSeer
#echo "Running the DDGNN-Random for 5 runs on CiteSeer Public Split"
#python multi_metrices_main.py --dataset CiteSeer --seeds 2025 --num_nodes 16  --runs 5 --weight_decay 0.005


#echo "Running the DDGNN-Strategic for 5 runs on CiteSeer Public Split"
#python multi_metrices_main.py --dataset CiteSeer --seeds 1234 --num_nodes 16 --runs 5 --strategy --weight_decay 0.005



echo "Running the DDGNN-Random for 5 runs on CiteSeer Complete Split"
python multi_metrices_main.py --dataset CiteSeer --seeds 42 --num_nodes 64  --runs 5 --split --weight_decay 0.005



echo "Running the DDGNN-Strategic for 5 runs on CiteSeer Complete Split"
python multi_metrices_main.py --dataset CiteSeer --seeds 42 --num_nodes 128 --runs 5 --strategy --split --weight_decay 0.005

echo "Running All 5 run experiments for PubMed"

#Run different configurations For PubMed
echo "Running the DDGNN-Random for 5 runs on PubMed Public Split"
python multi_metrices_main.py --dataset PubMed --seeds 72 --num_nodes 512  --runs 5 --weight_decay 0.0001


echo "Running the DDGNN-Strategic for 5 runs on PubMed Public Split"
python multi_metrices_main.py --dataset PubMed --seeds 2025 --num_nodes 512 --runs 5 --strategy --weight_decay 0.0001



echo "Running the DDGNN-Random for 5 runs on PubMed Complete Split"
python multi_metrices_main.py --dataset PubMed --seeds 72 --num_nodes 16  --runs 5 --split --weight_decay 0.0001



echo "Running the DDGNN-Strategic for 5 runs on PubMed Complete Split"
python multi_metrices_main.py --dataset PubMed --seeds 123 --num_nodes 16 --runs 5 --strategy --split --weight_decay 0.0001



echo "All experiments completed."

read -p "Press Enter to exit..."
