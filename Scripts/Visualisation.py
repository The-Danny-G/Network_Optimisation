# Functions for Visualisation and Comparison

# Packages
from functions import *
from optimised_functions import *
from GA import *
import pandas as pd
import bonesis
import math
import itertools
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from weasyprint import HTML


# Only looking at unique top L best models
def get_unique_lists_of_arrays(topL, topLscores, N):

    unique = []
    uniquescores = []

    unique.append(topL[0])
    uniquescores.append(topLscores[0])

    for i in range(1,len(topL)):

        model = topL[i]

        for j in range(len(unique)):

            alreadymodel = unique[j]
            sames = 0

            for k in range(N):

                if np.all(alreadymodel[k]==model[k]):

                    sames +=1

        if sames != N:

            unique.append(model)
            uniquescores.append(topLscores[i])
    
    return(unique, uniquescores)


#####################
# Plotting top L best model's distribution
#####################

def array_key(arr):
    return tuple(arr.flatten()) 

# Getting 'master order' of all states seen in the true matrix
def masterorder(N, truemat):

    vectors = truemat

    # Keys for truemat
    new_keys = {array_key(arr) for arr in truemat}

    # Begin the new ordering with truemat at the front 
    new_vectors = truemat.copy()

    # Add in anything from [0,1]^N not in truemat
    for arr in vectors:
        if array_key(arr) not in new_keys:
            new_vectors = np.vstack([new_vectors, arr])

    return(new_vectors)


# Matching probs to this ordered list
def reorderedprobs(mat,vec,orderedmat):

    output_dict = {array_key(arr): prob for arr, prob in zip(mat, vec)}

    ordered_probs = np.array([
        output_dict.get(array_key(arr), 0.0)   # 0.0 if missing
        for arr in orderedmat
    ])

    return(ordered_probs)

# Plotting
def bestplot(topL,topLscores, truematorder, truevec,lookup, tt_vars, N, n, prob, subset=False, columns=None):

    ### Plotting
    fig, axes, = plt.subplots(1,n+1,figsize=(15,5))

    # Plot observed distribution
    axes[0].bar(range(len(truevec[0:10])),truevec[0:10],alpha=.5,color='lightcoral')
    axes[0].set_title("Observed Distribution")
    axes[0].set_xlabel("State", size =15)
    axes[0].set_xticks(range(len(truevec[0:10])))
    axes[0].set_xticklabels([])

    for i in range(n):

        encoded_opt_rule = [lookup[j][rule] for j, rule in enumerate(topL[i])]

        a,mat,vec, = noisy_run_optimised_jit_seed(encoded_opt_rule, tt_vars, N, 10000, prob, 42)

        # Plot distribution of observed data
        axes[i+1].bar(range(len(truevec[0:10])),truevec[0:10],alpha=.5,color='lightcoral')

        if subset:

            a = a[:,columns]
            runmat, runvec = simtomatandvec(a, len(columns))

            # Match probabilities
            newprobs = reorderedprobs(runmat,runvec,truematorder)

        else:

            # Match probabilities
            newprobs = reorderedprobs(mat,vec,truematorder)

        # Overlay the distribution of the simulated network
        axes[i+1].bar(range(len(newprobs[0:10])),newprobs[0:10],alpha=.5,color='deepskyblue')
        axes[i+1].set_title(f"Network {i+1}",size=15)
        axes[i+1].set_xlabel("State",size = 15)
        axes[i+1].set_xticks(range(len(newprobs[0:10])))
        axes[i+1].set_xticklabels([])


########################
# Plotting top L model's rules (in DNF form)
########################

# Plotting table of DNF written rules for each model
def betternetworktable(indexed_rules,topL, nodes, rules_dict, n):

    # Node names and true network rules
    tabldata = np.column_stack((nodes,[rules_dict[nodes[i]][j] for i, j in enumerate(indexed_rules)]))
    tablnames = ["Nodes","True Network"]

    # Add all the best models which aren't the same as the true one
    for i in range(n):
        tabldata = np.column_stack((tabldata,[rules_dict[nodes[j]][k] for j, k in enumerate([round(x) for x in topL[i]])]))
        tablnames.append("Network # "+str(i))
    

    data = pd.DataFrame(tabldata,columns=tablnames)

    return(data)

# Visualising this table with appropriate colouring
def dataplotter(df, N, rule_height="20px", rule_width="100px"):

    # Labelling with colours
    labels = df.copy()

    # Basic colours for nodes and true rules
    labels.iloc[:,0] = [1 for i in range(N)]
    labels.iloc[:,1] = [2 for i in range(N)]

    n = labels.shape[1]
    m = labels.shape[0]

    # Creating labels for if the rules match the true rules
    for i in range(2,n):

        for j in range(m):

            if df.iloc[j,i] == df.iloc[j,1]:

                labels.iloc[j,i] = 3

            else:

                labels.iloc[j,i] = 4

    # Colour map
    color_map = {
        1: "#80a0f8",
        2: "#f5d182",
        3: "#aaff83",
        4: "#ff777e",
    }

    # Adding in colours of background label
    def color_from_labels(_):
        return labels.replace(
            {k: f"background-color: {v}" for k, v in color_map.items()}
        )
    
    # Styling
    output = df.style \
    .hide(axis='index')\
    .apply(color_from_labels, axis=None)\
    .format(precision=2) \
    .background_gradient(cmap="viridis") \
    .set_properties(**{
        "width": rule_width,
        "min-width": rule_width,
        "max-width": rule_width,
        "height": "auto",
        "word-wrap": "break-word",
        "overflow-wrap": "break-word",
        "white-space": "normal",
        "padding": "6px 4px",
        "border": "1px solid #003366",
        "text-align": "center",
        "font-size": "9pt",
        "color": "black"
    }) \
    .set_table_styles([
        {"selector": "th",
        "props": [("background-color", "#80a0f8"),
                    ("font-weight", "bold"),
                    ("font-size", "7pt"),
                    ("text-align", "center")]},

        {"selector": "table",
           "props": [("table-layout", "fixed")]},            

          {"selector": "th:first-child, td:first-child",
           "props": [
               ("width", "40px"),
               ("min-width", "40px"),
               ("max-width", "40px")
           ]}
    ])

    return(output)


########################
# Plotting top L model's rules (in Truth Table form)
########################

def analyze_ensembles(true_list, all_test_lists, gene_space, max_width_bits=4, show_constant=True):
    
    def get_styled_html(test_arr, true_arr, node_perms):
        # 1. Determine constant bits
        if len(node_perms) == 0:
            is_const = np.array([])
        elif len(node_perms) == 1:
            is_const = np.ones(len(node_perms[0]), dtype=bool)
        else:
            perm_matrix = np.array(node_perms)
            # A bit is constant if all permutations have the same value at that position
            is_const = np.all(perm_matrix == perm_matrix[0, :], axis=0)

        # 2. Build the bits
        html_bits = []
        for j, val in enumerate(test_arr):
            is_bit_constant = j < len(is_const) and is_const[j]
            
            if is_bit_constant:
                if not show_constant:
                    continue  # Skip purple bits if requested
                color = "#4B0082" # Purple
            elif val == true_arr[j]:
                color = "#2E8B57" # Green
            else:
                color = "#B22222" # Red
            
            html_bits.append(
                f'<div style="background-color:{color}; color:white; '
                f'width:20px; height:20px; display:flex; align-items:center; '
                f'justify-content:center; margin:1px; border-radius:2px; '
                f'font-family:monospace; font-size:12px; flex-shrink:0;">'
                f'{int(val)}</div>'
            )

        # 3. Handle empty rows (if all bits were constant and hidden)
        if not html_bits:
            return '<span style="color:gray; font-style:italic; font-size:10px;">All Constant</span>'

        # 4. Wrap in flex container
        container_width = max_width_bits * 22 
        return (
            f'<div style="display:flex; flex-wrap:wrap; width:{container_width}px; '
            f'justify-content:start; padding:5px;">'
            f'{"".join(html_bits)}'
            f'</div>'
        )

    # 5. Generate the DataFrame
    data = {}
    for idx, test_list in enumerate(all_test_lists):
        col_name = f"Ensemble_{idx}"
        data[col_name] = [
            get_styled_html(test_list[i], true_list[i], gene_space[i]) 
            for i in range(len(test_list))
        ]

    return pd.DataFrame(data)

# For saving as pdf
def pdf_analyze_ensembles(nodes,true_list, all_test_lists, gene_space, max_width_bits=4, show_constant=True):
    
    def get_styled_html(test_arr, true_arr, node_perms):
        # 1. Determine constant bits
        if len(node_perms) == 0:
            is_const = np.array([])
        elif len(node_perms) == 1:
            is_const = np.ones(len(node_perms[0]), dtype=bool)
        else:
            perm_matrix = np.array(node_perms)
            # A bit is constant if all permutations have the same value at that position
            is_const = np.all(perm_matrix == perm_matrix[0, :], axis=0)

        # 2. Build the bits
        html_bits = []
        for j, val in enumerate(test_arr):
            is_bit_constant = j < len(is_const) and is_const[j]
            
            if is_bit_constant:
                if not show_constant:
                    continue  # Skip purple bits if requested
                color = "#4B0082" # Purple
            elif val == true_arr[j]:
                color = "#2E8B57" # Green
            else:
                color = "#B22222" # Red
            
            html_bits.append(
                        f'<div style="background-color:{color}; color:white; '
                        f'width:20px; height:20px; display:inline-block; ' # Changed to inline-block
                        f'line-height:20px; text-align:center; ' # Center text without flex
                        f'margin:1px; border-radius:2px; '
                        f'font-family:monospace; font-size:12px;">'
                        f'{int(val)}</div>'
                    )

        # 3. Handle empty rows (if all bits were constant and hidden)
        if not html_bits:
            return '<span style="color:gray; font-style:italic; font-size:10px;">All Constant</span>'

        # 4. Wrap in flex container
        container_width = max_width_bits * 24 # Adjusted slightly for margins
        return (
            f'<div style="width:{container_width}px; '
            f'line-height: 0; ' # Removes extra vertical spacing between rows
            f'padding:5px; word-wrap: break-word;">'
            f'{"".join(html_bits)}'
            f'</div>'
        )

    # 5. Generate the DataFrame
    data = {}
    for idx, test_list in enumerate(all_test_lists):
        col_name = f"Network_{idx+1}"
        data[col_name] = [
            get_styled_html(test_list[i], true_list[i], gene_space[i]) 
            for i in range(len(test_list))
        ]

    df = pd.DataFrame(data)

    df.index = nodes

    # 2. Convert to HTML (Make sure index=True, which is the default)
    html_table = df.to_html(escape=False, index=True)

    # 3. Enhanced Academic CSS for Row/Column Headers
    academic_style = """
    <style>
    @page {
        size: 280mm 250mm;
        margin: 10mm;
    }
    body {
        font-family: "Times New Roman", serif;
        width: fit-content;
    }
    table {
        border-collapse: collapse;
        width: fit-content;
        border-top: 2.0pt solid #111;
        border-bottom: 2.0pt solid #111;
    }
    /* Style for Column Names */
    th {
        padding: 12px;
        border-bottom: 1.0pt solid #111;
        font-variant: small-caps;
        text-align: center;
    }
    /* Style for the Row Names (the Index) */
    th[scope="row"], td:first-child {
        font-weight: bold;
        text-align: right;
        padding-right: 20px;
        border-right: 1.0pt solid #eee; /* Slight separator for the names */
    }
    td {
        padding: 10px;
        border-bottom: 0.1pt solid #eee;
    }
    </style>
    """

    full_html = f"<html><head>{academic_style}</head><body>{html_table}</body></html>"

    return(full_html)

########################
# Plotting consensus of top L model's rules (in Truth Table form)
########################

def analyze_consensus(true_list, all_test_lists, gene_space, max_width_bits=4):
 
    num_nodes = len(true_list)
    num_ensembles = len(all_test_lists)
    
    def get_consensus_html(node_idx):
        true_arr = true_list[node_idx]
        node_perms = gene_space[node_idx]
        
        # 1. Identify constant bits to skip
        if len(node_perms) == 0:
            is_const = np.array([])
        elif len(node_perms) == 1:
            is_const = np.ones(len(node_perms[0]), dtype=bool)
        else:
            perm_matrix = np.array(node_perms)
            is_const = np.all(perm_matrix == perm_matrix[0, :], axis=0)

        # 2. Collect bits for this node across ALL ensembles
        # Shape: (num_ensembles, num_bits)
        node_bits_across_ensembles = np.array([ensemble[node_idx] for ensemble in all_test_lists])
        
        # 3. Build the HTML bits
        html_bits = []
        for j in range(len(true_arr)):
            if j < len(is_const) and is_const[j]:
                continue # Skip purple
            
            # Calculate what percentage of models chose '1'
            mean_val = np.mean(node_bits_across_ensembles[:, j])
            true_val = true_arr[j]
            
            # Determine agreement: How many models agreed with the TRUE value?
            agreement_with_truth = mean_val if true_val == 1 else (1 - mean_val)
            
            # Color Mapping:
            # High agreement with truth = Solid Green
            # Low agreement with truth (High agreement with WRONG value) = Solid Red
            # 50/50 split = Muted/Brownish or Yellow
            if agreement_with_truth > 0.5:
                # Scale from 0.5 (neutral) to 1.0 (pure green)
                alpha = agreement_with_truth
                color = f"rgba(46, 139, 87, {alpha})" # Green
            else:
                # Scale from 0.5 (neutral) to 0.0 (pure red)
                alpha = 1 - agreement_with_truth
                color = f"rgba(178, 34, 34, {alpha})" # Red

            # Use the 'most popular' bit value as the text to display
            display_val = 1 if mean_val >= 0.5 else 0

            html_bits.append(
                f'<div style="background-color:{color}; color:white; '
                f'width:20px; height:20px; display:flex; align-items:center; '
                f'justify-content:center; margin:1px; border-radius:2px; '
                f'font-family:monospace; font-size:10px; flex-shrink:0;" '
                f'title="Agreement: {agreement_with_truth:.2%}"> '
                f'{display_val}</div>'
            )

        if not html_bits:
            return '<span style="color:gray; font-style:italic; font-size:10px;">All Constant</span>'

        container_width = max_width_bits * 22 
        return (
            f'<div style="display:flex; flex-wrap:wrap; width:{container_width}px; '
            f'justify-content:start; padding:5px;">'
            f'{"".join(html_bits)}'
            f'</div>'
        )

    # Generate one column representing the consensus
    consensus_data = [get_consensus_html(i) for i in range(num_nodes)]
    df = pd.DataFrame(consensus_data, columns=["Model Consensus"])
    
    return df

##################
## Function for animating GA over time
##################

# Function for plotting
def plot_combined_ga_animated(scores_list, skip_start=True, alpha=0.8, figsize=(14, 6), interval=500, bins=20):
    
    # 1. Optionally skip the first 10%
    if skip_start:
        start_idx = int(len(scores_list[0]) * 0.1)
    else:
        start_idx = 0
        
    relevant_scores = [arr[start_idx:] for arr in scores_list]
    
    # 2. Setup Figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Calculate global bounds for consistency
    all_data = np.concatenate(relevant_scores)
    s_min, s_max = np.min(all_data), np.max(all_data)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(relevant_scores)))

    def animate(frame):
        ax1.clear()
        ax2.clear()
        
        scores = relevant_scores[frame]
        x = range(len(scores))
        
        # --- Left Plot: Linear Generations ---
        ax1.scatter(x, scores, s=30, color=colors[frame], alpha=alpha)
        ax1.plot(x, scores, color=colors[frame], alpha=alpha * 0.3, linewidth=1)
        ax1.set_ylim(s_min, s_max) 
        # Note: Added start_idx here to keep the title generation count accurate
        ax1.set_title(f"Gen {start_idx + frame + 1}: Population View")
        ax1.set_ylabel("Scores")
        ax1.set_xlabel("Individual Index")
        ax1.grid(True, alpha=0.2)

        # --- Right Plot: Flipped Distribution ---
        ax2.hist(scores, bins=bins, range=(s_min, s_max), 
                orientation='horizontal', 
                color=colors[frame], edgecolor='white', alpha=0.8)
        
        ax2.set_ylim(s_min, s_max) 
        ax2.set_title("Score Density")
        ax2.set_xlabel("Count")
        ax2.grid(True, alpha=0.2)

    anim = FuncAnimation(fig, animate, frames=len(relevant_scores), 
                        interval=interval, blit=False)
    
    plt.tight_layout()
    return anim

# Function for looking at truth table formats
def get_logic_dataframe(rules_vector, var_names):
    # 1. Calculate required variables
    num_vars = int(math.log2(len(rules_vector)))
    
    # 2. Validation check
    if len(var_names) != num_vars:
        raise ValueError(f"Expected {num_vars} names for a vector of length {len(rules_vector)}, but got {len(var_names)}.")

    # 3. Create the input combinations
    # Standard truth table order (True, True -> False, False)
    table_inputs = list(itertools.product([0, 1], repeat=num_vars))
    
    # 4. Build the DataFrame
    df = pd.DataFrame(table_inputs, columns=var_names)
    
    # 5. Add the results column
    df['Outcome'] = rules_vector
    
    return df

# Calculating bias per node
def calculate_node_bias(tt, names):
    n = int(np.log2(len(tt)))
    biases = {}
    
    for i in range(n):
        bit_pos = n - 1 - i
        on_states = []  # Output when node i is 1
        off_states = [] # Output when node i is 0
        
        for idx, val in enumerate(tt):
            if (idx >> bit_pos) & 1:
                on_states.append(val)
            else:
                off_states.append(val)
        
        # Bias = Mean output when ON - Mean output when OFF
        biases[names[i]] = np.mean(on_states) - np.mean(off_states)
        
    return biases

# Function for performing a logistic regression on various model parameter traits
def regressor(node_idx, tol, perms, nodes, rules_dict, gene_space):

    y_vals = np.where(np.array(perms[node_idx]) < tol, 0, 1)

    N = len(perms[node_idx])
    plot_genes = sorted(sympify(rules_dict[nodes[node_idx]][0]).free_symbols, key=lambda x: x.name)
    plot_genes = [str(x) for x in plot_genes]

    tot_bias = [(np.sum(x)/len(x)) for x in gene_space[node_idx]]

    df2 = pd.DataFrame({'Metric':y_vals,'Total_Bias':tot_bias,})
    df2[plot_genes] = 0
    df2

    for i in range(N):

        nodebias = calculate_node_bias(gene_space[node_idx][i], plot_genes)
        df2.iloc[i,2:] = np.array(list(nodebias.values()))

    df2['Overactivation'] = 0
    df2['Leak'] = 0

    for i in range(N):

        rule = gene_space[node_idx][i]

        if rule[0] == 1:

            df2.loc[i,'Leak'] = 1

        if rule[2**(len(plot_genes))-1] == 0:

            df2.loc[i,'Overactivation'] = 1

    #print(df2)

    y = df2['Metric']
    X = df2.drop(columns=['Metric'])
    X.columns = X.columns.astype(str)

    for j in range(len(plot_genes)):

        X[f'Bias_&_{str(plot_genes[j])}'] = X[str(plot_genes[j])] * X['Total_Bias']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    log_reg = LogisticRegression()
    log_reg.fit(X_scaled, y)

    # Coefficients
    weights = pd.DataFrame({
        'Variable': X.columns,
        'Weight': log_reg.coef_[0]
    }).sort_values(by='Weight', key=abs, ascending=False)

    return(weights)

def box_plotter(num_chroms, indexed_gene_space, lookup, truerules,N,encoded_topL):

    # Generating random networks
    np.random.seed(101)

    topL_rand = []

    for i in range(num_chroms):

        network = []

        for j in range(N):

            indlist = indexed_gene_space[j]

            ind = np.random.randint(0,len(indlist))

            network.append(ind)

        topL_rand.append(network)

    encoded_topL_rand = [[lookup[j][rule] for j, rule in enumerate(atopL)] for atopL in topL_rand]

    # Plotting
    rand_dists = [basic_hamming(chrom, truerules) for chrom in encoded_topL_rand]

    opt_dists = [basic_hamming(chrom, truerules) for chrom in encoded_topL]

    fig, ax = plt.subplots()
    plot = ax.boxplot([rand_dists, opt_dists], labels = ['Random', 'Optimised'],patch_artist=True)
    ax.set_ylabel('Hamming Distance')

    plot['boxes'][0].set_facecolor("#AE51F0") 
    plot['boxes'][1].set_facecolor("#F0CB51")