#!/bin/bash

#SBATCH --job-name=parallel_optimiser
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --mem=2G
#SBATCH --account=MATH022462

# Define the function
report_time() {
    local start_time=$(date +%s)
    
    # Run the command passed to the function
    "$@"
    
    local end_time=$(date +%s)
    local elapsed=$(( end_time - start_time ))
    
    echo "-------------------------------------------"
    echo "Execution Time: $((elapsed / 60))m $((elapsed % 60))s"
    echo "-------------------------------------------"
}

# Define number of threads used for numba
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Run basic optimisation with chosen parameters
#report_time python3 Optimisation_Run_basic.py -rns 10000 -p 0.2 -pop 700 -mut 0.3 -gen 100 -mutm 1 -tt False

# Run scboolseq optimisation with chosen parameters
#report_time python3 Optimisation_Run_scbool.py -rns 10000 -p 0.2 -pop 700 -mut 0.3 -gen 100 -mutm 1 -tt False

# Run scrna-data optimisation with chosen parameters
#report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 1000 -mut 0.3 -gen 25 -mutm 1 -tt False

#report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 1000 -mut 0.3 -gen 50 -mutm 1 -tt False

report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 2000 -mut 0.3 -gen 25 -mutm 1 -tt False

