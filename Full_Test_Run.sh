#!/bin/bash

# Two original notebooks showing the method on the toy model
./run_notebook.sh Notebooks/Toy_Model/Experiments.ipynb 3.10.12
./run_notebook.sh Notebooks/Toy_Model/Model_Similarity.ipynb 3.10.12

# Then the same done to the Krumseik model
./run_notebook.sh Notebooks/Literature_Models/Krumsiek.ipynb 3.10.12

# Then moving into real data, first we run the scRNA data and scBoolSeq
./run_notebook.sh Notebooks/scRNA-Seq_Data/scRNA_Seq_Data.ipynb 3.10.12
./run_notebook.sh Notebooks/scRNA-Seq_Data/scBoolSeq.ipynb 3.14.0

# Then apply this to Krumseik again
#./run_notebook.sh Notebooks/Literature_Models/Krumsiek_scBoolSeq.ipynb 3.10.12   # Needs fixing 
./run_notebook.sh Notebooks/Literature_Models/Krumsiek_scRNASeq.ipynb 3.10.12

# Then the code assigning phenotypes
./run_notebook.sh Notebooks/scRNA-Seq_Data/Phenotypes.ipynb 3.10.12

# Then finally the after-the-fact extra visualisation plots
./run_notebook.sh Notebooks/Visualisations/Animations.ipynb 3.10.12
./run_notebook.sh Notebooks/Visualisations/Trajectories.ipynb 3.10.12
