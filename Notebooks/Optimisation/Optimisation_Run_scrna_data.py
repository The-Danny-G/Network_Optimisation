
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

model='Krumsiek'
model_path = "../../Models/CellCollective/Krumsiek"
method = "scrna_data_rest"

################################# Altered functions for allowing removal of edges

def dnf_to_tt2(dnf_expr_str, node):
    # Convert string to sympy expression
    expr = sympify(dnf_expr_str)
    
    # Get all variables used in the expression
    #variables = sorted(expr.free_symbols, key=lambda x: x.name)
    variables = sorted(list(dom.predecessors(node))
)
    
    # Generate all combinations of truth values
    combinations = list(product([False, True], repeat=len(variables)))
    
    # Evaluate the expression for each combination
    result_array = []
    for combo in combinations:
        env = dict(zip(variables, combo))
        result = expr.subs(env)
        result_array.append(int(bool(result)))
        #print(result)
    
    return result_array, [str(val) for val in variables]

def encodedallrules2(nodes, rules_dict):

    tt_rules_vars = []
    tt_rules = []

    for i in range(len(nodes)):

        node = nodes[i]
        rules = rules_dict[node]

        # Creating blank arrays
        tt_rule = []
        tt_rules_var = []

        # Look through every possible rule
        for j in range(len(rules)):

            val1, val2 = dnf_to_tt2(rules[j],node)

            val2 = [int(np.where(v==nodes)[0][0]) for v in val2]

            val1 = np.array(val1)
            val2 = np.array(val2)

            tt_rule.append(val1)
            tt_rules_var.append(val2)

        tt_rules.append(tt_rule)
        tt_rules_vars.append(tt_rules_var[0])

    return(tt_rules, tt_rules_vars)

####################################################### Loading everything (missing edges allowed)
with open(model_path+str('.txt'), 'r') as file:
    test = file.read()

# Converting to .bnet file
new_test = exp_to_bnet(test)

with open(model_path+str('.bnet'), 'w') as file:
    file.write(new_test)

# Load true network as a .bnet file
truenet = bonesis.BooleanNetwork(model_path+str('.bnet'))

with open(model_path+str('.bnet'), 'r') as file:
    test = file.read()

# Converting to sif file for generality
new_test = bnet_to_signed_sif(test)

with open(model_path+str('.sif'), 'w') as file:
    file.write('\n'.join(new_test))

################################################
# REMOVE EDGES HERE
# Loading network from influence graph
dom = bonesis.InfluenceGraph.from_sif(model_path+str('.sif'), exact = True)
################################################

# Random data for BoNesis to run
data = {
"zero": {n: 0 for n in dom}, # all nodes are 0  
}

# Run BoNesis
bo = bonesis.BoNesis(dom, data)

# Get vector of nodes
nodes = np.array([str(x) for x in dom.nodes])

# Order nodes to be consistent
nodes = np.sort(nodes)

# Counting number of networks
N = len(nodes)

#################
### Converting to Gene Space
#################

# Getting all possible functions per node
projs = bo.local_functions()

# Getting a dictionary of all rules and converting from Bonesis format
#rules_dict = projs.as_dict()

###################
# OR using a restricted version

with open('../../Data/Synthetic/restrict_rules_dict.pkl', 'rb') as f:
    dump = pickle.load(f)

rules_dict = dump

###################

print("1111")
print(rules_dict)


# (reordering?)
#rules_dict = {k: rules_dict[k] for k in nodes if k in rules_dict}
rules_dict = {k: rules_dict[k] for k in nodes}
rules_dict = {k: [marktonot(item) for item in v] for k, v in rules_dict.items()}

print("2222")
print(rules_dict)

# Converting dictionary to a list compatible with pygad
gene_space = list(encodedallrules2(nodes, rules_dict))[0]
tt_vars = list(encodedallrules2(nodes, rules_dict))[1]

# Encoding for use in pygad
indexed_gene_space = [list(range(len(g))) for g in gene_space]

indexed_gene_space

##################
#### Dictionaries for going between one and the other
##################

# Dictionary for getting character rules from the strings
lookup = []
for gene in gene_space:
    reverse_map = {i: val for i, val in enumerate(gene)}
    lookup.append(reverse_map)


###############
# Encoding true network
###############    

truerule = {node: marktonot(rule) for node, rule in truenet.items()}

# Add missing nodes to truerule with a recurrence relation
for node in rules_dict.keys():
    if node not in truerule:
        truerule[node] = node  # Assign the rule as the node itself

# Reorder truerule dictionary to match the order of nodes
truerule = {node: truerule[node] for node in nodes}

rules_only = [rule for node, rule in truerule.items()]

truerules, truevars = encodedrules(rules_only, nodes)

###############
# Printing information
###############
print("Successfully loaded")
print(f"Nodes: {len(dom.nodes)}, Edges: {len(dom.edges)}")

##################################################################

# Loading binarized hematopoeiesis data
binary = np.load("../../Data/GSE81682/GSE81682_Haematopoiesis_Raw_bin.npy")

# Converting to mat and vec
truemat, truevec = simtomatandvec(binary, 11)

# Indexing true rule
indexed_rules = []
    
#for i, rule in enumerate(truerules):
#    idx = next(j for j, item in enumerate(gene_space[i]) if np.array_equal(item, rule))
#    indexed_rules.append(idx)

pop = master_pop

print("About to GA...")

# Genetic algorithm with altered metric to only compare 5 observed nodes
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
    num_tries=master_gens,
    subset = True,
    columns=[8,6,4,9,7,5,0,2,3,10,1],
    elite_size=round(pop*0.1),  # Keep top 10% solutions
    selection_type="rank",  # or "tournament"
    crossover_prob=0.5,
    L = 100,
    trackopt = True,
    mut_method = 1
)


# Making everything positive
gen_scores = [[-x for x in arr] for arr in gen_scores]

folder = f'{model}_{method}_{master_pop}_{master_gens}_mut{mut_method}_10{track_ten}'

output_dir = f'../../Data/results/{folder}'
os.makedirs(output_dir, exist_ok=True)

np.save(f'{output_dir}/gen_scores_{folder}.npy', gen_scores)
np.save(f'{output_dir}/gen_dists_{folder}.npy', gen_model_dists)

np.save(f'{output_dir}/topL_{folder}.npy', topL)
np.save(f'{output_dir}/topLscores_{folder}.npy', topLscores)
