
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
method = 'basic'

# Loading everything
N, nodes, lookup, tt_vars, indexed_gene_space, rules_dict, gene_space, truerules, truevars, dom = setup(f'../../Models/CellCollective/{model}')

# Simulating 'true dataset'
a,truemat,truevec = noisy_run_optimised_jit_seed(truerules,truevars,N,10000,0.2,43)

# Indexing true rule
indexed_rules = []
    
for i, rule in enumerate(truerules):
    idx = next(j for j, item in enumerate(gene_space[i]) if np.array_equal(item, rule))
    indexed_rules.append(idx)

pop = master_pop

# Run genetic algorithm
test_pop, topL, topLscores, fitness_history, gen_scores, gen_model_dists = myGA(
    N=N,
    nodes = nodes,
    truemat = truemat,
    truevec = truevec,
    lookup = lookup,
    tt_vars = tt_vars,
    prob = 0.2,
    seed = 42,
    pop_size=pop,
    indexed_gene_space=indexed_gene_space,
    num_gens=10,
    num_parents=round(0.5*pop),
    mut_rate=0.3,
    runs=10000,
    gene_space=gene_space,
    truerules=truerules,
    num_tries=10,
    elite_size=round(pop*0.1), 
    selection_type="rank", 
    crossover_prob=0.5,
    L = 100,
    trackopt = True,
    mut_method = 1
)

# Making everything positive
gen_scores = [[-x for x in arr] for arr in gen_scores]

# Define new folder based off specific experiment
folder = f'{model}_{method}_{master_pop}_{master_gens}_mut{mut_method}_10{track_ten}'

# Make folder
output_dir = f'../../Data/results/{folder}'
os.makedirs(output_dir, exist_ok=True)

# Save optimisation scores and top models
np.save(f'{output_dir}/gen_scores_{folder}.npy', gen_scores)
np.save(f'{output_dir}/gen_dists_{folder}.npy', gen_model_dists)

np.save(f'{output_dir}/topL_{folder}.npy', topL)
np.save(f'{output_dir}/topLscores_{folder}.npy', topLscores)