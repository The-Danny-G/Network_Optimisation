#!/bin/bash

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

# Run basic optimisation with chosen parameters
#report_time python3 Optimisation_Run_basic.py -rns 10000 -p 0.2 -pop 700 -mut 0.3 -gen 100 -mutm 1 -tt False

# Run scboolseq optimisation with chosen parameters
#report_time python3 Optimisation_Run_scbool.py -rns 10000 -p 0.2 -pop 700 -mut 0.3 -gen 100 -mutm 1 -tt False

# Run scrna-data optimisation with chosen parameters
#report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 1000 -mut 0.3 -gen 25 -mutm 1 -tt False

#report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 1000 -mut 0.3 -gen 50 -mutm 1 -tt False

report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 1000 -mut 0.3 -gen 25 -mutm 1 -tt False

report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 1000 -mut 0.3 -gen 50 -mutm 1 -tt False

report_time python3 Optimisation_Run_scrna_data.py -rns 10000 -p 0.2 -pop 2000 -mut 0.3 -gen 25 -mutm 1 -tt False

