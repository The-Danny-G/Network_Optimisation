from numba import njit, prange, types
from numba.typed import List
import numpy as np
from scipy.spatial.distance import jensenshannon
from functions import *
from optimised_functions import *


#### Evaluate metric for every chromosome

# Defining parallel njit function for fast population sims
@njit(parallel=True)
def supersim(decoded_pop_numba, tt_vars, N, runs, prob, seed, pop_size, vector_type, inner_list_type):
    vecs = List.empty_list(vector_type)
    mats = List.empty_list(inner_list_type)
    indices = List.empty_list(types.int64)
    
    for i in prange(pop_size):
        a, mat1, vec1 = noisy_run_optimised_jit_seed(decoded_pop_numba[i], tt_vars, N, runs, prob, seed)
        
        vecs.append(vec1)
        mats.append(mat1)
        indices.append(i)
    
    return mats, vecs, indices


# All the non numba part
def metric(mat1, vec1,truemat, truevec, nodes):

    union = sim_union(mat1, truemat, vec1, truevec)
    p = np.nan_to_num(union[:,len(nodes)], nan=0)
    q = np.nan_to_num(union[:,(len(nodes)+1)], nan=0)
    dist = jensenshannon(p,q)*(-1)

    return(dist)
    
# All the non numba part
def metric2(mat1, vec1,truemat, truevec, nodes, tol):

    union = sim_union(mat1, truemat, vec1, truevec)
    p = np.nan_to_num(union[:,len(nodes)], nan=0)
    q = np.nan_to_num(union[:,(len(nodes)+1)], nan=0)

    peak = max(np.concatenate((p,q)))

    idxs_to_keep = []

    for i in range(len(q)):

        if not ((p[i] < tol*peak) & (q[i] < tol*peak)):

            idxs_to_keep.append(i)
        
    p = [p[i] for i in idxs_to_keep]
    q = [q[i] for i in idxs_to_keep]

    dist = jensenshannon(p,q)*(-1)

    return(dist)

# Evaluation of metric for all elements of population
def popeval(pop,pop_size,runs,truemat,truevec,lookup,tt_vars,N,prob,seed,nodes):

    # Creating decoded input for numba
    decoded_pop = []

    # Changing from index form to numba sim form for every chrom
    for i in range(pop_size):

        decoded_rules = [lookup[j][rule] for j, rule in enumerate(pop[i])]

        decoded_pop.append(decoded_rules)   

    # Converting list of list of arrays to List of List of arrays
    decoded_pop_numba = List()

    for sub_list in decoded_pop:
        inner_typed = List()
        for arr in sub_list:
            inner_typed.append(arr)
        
        decoded_pop_numba.append(inner_typed)

    # Parallel simulating

    #mats, vecs = supersim(decoded_pop_numba,tt_vars,N,runs,prob,seed,pop_size,types.float64[:],types.ListType(types.float64[:]))
    mats, vecs, indices = supersim(decoded_pop_numba,tt_vars,N,runs,prob,seed,pop_size,types.float64[:],types.ListType(types.float64[:]))

    # Evaluating metric

    # Create a mapping from index to position
    index_map = {indices[i]: i for i in range(len(indices))}
    # Reorder mats and vecs according to original order
    mats = [mats[index_map[i]] for i in range(pop_size)]
    vecs = [vecs[index_map[i]] for i in range(pop_size)]


    met = [metric2(a,b,truemat,truevec,nodes,0.05) for a,b in zip(mats, vecs)]

    return(met)
    
    
    
    
###################   
# Genetic algorithm
################### 


# 1) Selection function with tournament option
def selection_func(pop, fitnesses, num_parents, selection_type="rank", tournament_size=3):

    if selection_type == "rank":
        # Rank all chroms by their fitness
        ranked_indices = np.argsort([-x for x in fitnesses])
        ranked_chroms = [pop[i] for i in ranked_indices]
        return ranked_chroms[0:num_parents]
    
    elif selection_type == "tournament":
        # Tournament selection
        parents = []
        for _ in range(num_parents):
            tournament_idx = np.random.choice(len(pop), tournament_size, replace=False)
            winner_idx = tournament_idx[np.argmax([fitnesses[i] for i in tournament_idx])]
            parents.append(pop[winner_idx].copy())
        return parents

# 2) Crossover function with tunable crossover probability
def crossover_func(N,parents, pop_size, crossover_prob=0.5):

    children = []

    for i in range(pop_size):
        parent1 = parents[np.random.choice(len(parents))]
        parent2 = parents[np.random.choice(len(parents))]

        child = np.zeros(N)

        # Pick random parent gene for each gene in the child
        for j in range(N):
            alpha = np.random.uniform(0, 1)
            if alpha < crossover_prob:
                child[j] = parent1[j]
            else:
                child[j] = parent2[j]

        children.append(child)

    return children

# 3) Mutation function - optimized to avoid unnecessary copies
def mutation_func(N,pop, rate, pop_size,indexed_gene_space):

    mut_pop = []

    for i in range(pop_size):
        chrom = pop[i].copy()
        mutated = False

        # Go through each gene with a random chance of mutation
        for j in range(N):
            chance = np.random.uniform(0, 1)

            if chance < rate:
                possible_genes = [item for item in indexed_gene_space[j] if item != chrom[j]]

                if len(possible_genes) > 0:
                    new_gene = np.random.choice(possible_genes)
                    chrom[j] = new_gene
                    mutated = True

        mut_pop.append(chrom)

    return mut_pop
    
    
import time
def myGA(N, nodes, truemat, truevec, lookup, tt_vars, prob, seed, pop_size, indexed_gene_space, num_gens, num_parents, mut_rate, runs,
         elite_size=5, selection_type="rank", crossover_prob=0.5, L=5):

    ### Random initial population of chromosomes
    pop = []

    for i in range(pop_size):

        chrom = np.zeros(N)

        for j in range(N):

            chrom[j] = np.random.choice(indexed_gene_space[j])

        pop.append(chrom)

    # Track top L solutions and their scores across all generations
    top_L_solutions = []  # List of tuples: (fitness, chromosome)
    fitness_per_gen = []

    ### Algorithm

    for gen in range(num_gens):

        # 1) Evaluate all chromosomes in population
        scores = popeval(pop,pop_size,runs,truemat,truevec,lookup,tt_vars,N,prob,seed,nodes)
        current_best = max(scores)
        fitness_per_gen.append(current_best)

        # 2) Update top L solutions across all generations
        for chrom, score in zip(pop, scores):
            top_L_solutions.append((score, chrom.copy()))
        
        # Sort by fitness (descending) and keep only top L
        top_L_solutions.sort(key=lambda x: x[0], reverse=True)
        top_L_solutions = top_L_solutions[:L]

        # 3) Generate parents by these scores
        parents = selection_func(pop, scores, num_parents, selection_type=selection_type)    

        # 4) Generate children
        children = crossover_func(N, parents, pop_size - elite_size, crossover_prob=crossover_prob)

        # 5) Random mutation in the children
        mut_children = mutation_func(N, children, mut_rate, pop_size - elite_size,indexed_gene_space)

        # 6) Elitism: keep the best solutions from current population
        elite_indices = np.argsort([-x for x in scores])[:elite_size]
        elite = [pop[i].copy() for i in elite_indices]

        # 7) Let the children become the population
        pop = elite + mut_children

    # Extract top L chromosomes and scores
    top_L_scores = [x[0] for x in top_L_solutions]
    top_L_chroms = [x[1] for x in top_L_solutions]

    return pop, top_L_chroms, top_L_scores, fitness_per_gen
