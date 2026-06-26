
################################
# Loading in packages
import sys, os; sys.path.append(os.path.abspath(os.path.join(os.path.dirname('Experiments.ipynb'), '../../Scripts')))
from functions import *
from optimised_functions import *
from GA import *
import pandas as pd
import bonesis
import itertools
import numpy as np
import os
import argparse
import pickle
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter 



##################################
### Running experiments
##################################

#### Master variables
parser = argparse.ArgumentParser(description="HPC Script")
parser.add_argument('-rns', '--master_runs', 
                    type=int)
parser.add_argument('-p', '--master_prob', 
                    type=float)
parser.add_argument('-pop', '--master_pop', 
                    type=int)
parser.add_argument('-mut', '--master_mut_rate', 
                    type=float)
parser.add_argument('-gen', '--master_gens', 
                    type=int)
parser.add_argument('-mutm','--mut_method', type=int)
parser.add_argument('-tt','--track_ten',type=bool)

args = parser.parse_args()
master_runs = args.master_runs
master_prob = args.master_prob
master_pop = args.master_pop
master_mut_rate = args.master_mut_rate
master_gens = args.master_gens
mut_method = args.mut_method
track_ten = args.track_ten

################
## 1) Genetic Algorithm
################

model = 'Krumsiek_mod'
method = 'scbool'

# Loading everything
N, nodes, lookup, tt_vars, indexed_gene_space, rules_dict, gene_space, truerules, truevars, dom = setup(f'../../Models/CellCollective/{model}')

# Load lists of noisy mats and noisy vecs
with open("../../Data/scboolmats_mod.pkl", "rb") as f:
    noisy_mats = pickle.load(f)

with open("../../Data/scboolvecs_mod.pkl", "rb") as f:
    noisy_vecs = pickle.load(f)

# List of list of top scores
Ls = []
Lscores = []

# Perform optimisation for each dataset
for i in range(len(noisy_mats)):

    # Simulating 'true dataset'
    truemat = noisy_mats[i]
    truevec = noisy_vecs[i]

    # Indexing true rule
    indexed_rules = []
        
    for i, rule in enumerate(truerules):
        idx = next(j for j, item in enumerate(gene_space[i]) if np.array_equal(item, rule))
        indexed_rules.append(idx)

    pop = master_pop

    print("About to GA...")

    test_pop, topL, topLscores, fitness_history, gen_scores, gen_model_dists = myGA(
        N=N,
        nodes = nodes,
        truemat = truemat,
        truevec = truevec,
        lookup = lookup,
        tt_vars = tt_vars,
        prob = 0.2,
        seed = 101,
        pop_size=pop,
        indexed_gene_space=indexed_gene_space,
        num_gens=10,
        num_parents=round(0.5*pop),
        mut_rate=0.3,
        runs=10000,
        gene_space=gene_space,
        truerules=truerules,
        num_tries=10,
        elite_size=round(pop*0.1),  # Keep top 10% solutions
        selection_type="rank",  # or "tournament"
        crossover_prob=0.5,
        L = 100,
        trackopt = True,
        mut_method = 1
    )

    print("GA Completed!!")

    Ls.append(topL)
    Lscores.append(topLscores)

# Send all top models for each round of optimisation to a pickle file
with open('../../Data/results/full_scbool_data.pkl', 'wb') as f:
    pickle.dump([Ls, Lscores], f)