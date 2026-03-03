import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.nets.nets import create_network
from src.problems.IBM import IBMProblem

data_dir = os.path.join(project_root, 'data', 'csv')
output_dir = os.path.join(os.path.dirname(__file__), 'output')

# ----------------------
# Parameter Setup
# ----------------------
budget_values = [5, 10, 15, 20]
algorithms = ["greedy", "degree", "random"]
propagation_models = ['IC', 'LT']
model_params = {
    'IC': {'p': 0.3, 'max_steps': 15},
    'LT': {'thresholds': None}
}
network_files = [
    'RG_network_100.csv',
    'ER_network_100.csv',
    'BA_network_100.csv',
    'WS_network_100.csv'
]
repeats = 5
seed_nodes = [1, 2, 3]
random_state = None

assign_network_files = 'WS_network_100.csv'
assign_model_type = 'IC'
assign_algo_name = 'greedy'


# ----------------------
# 1. Different Algorithms Comparison Experiment
# ----------------------
algo_comparison_data = []

network_path = os.path.join(data_dir, assign_network_files)
graph = create_network('real', file_path=network_path)

for algo in algorithms:
    for k in budget_values:
        for i in range(repeats):
            ibm_problem = IBMProblem(
                graph=graph,
                budget=k,
                competitor_seeds=seed_nodes,
                model_type=assign_model_type,
                network_type=None,
                network_params=model_params[assign_model_type],
                repeats=repeats,
                algorithm=algo,
                random_state=None
            )
            blocked_nodes = ibm_problem.solve()
            evaluation = ibm_problem.evaluate_blocking_effectiveness(blocked_nodes)
            
            algo_comparison_data.append({
                "Algorithm": algo,
                "Budget": k,
                "R(Seeds)": evaluation['influence_with_blocking']
            })

algo_comparison_df = pd.DataFrame(algo_comparison_data)
algo_comparison_mean_df = algo_comparison_df.groupby(['Budget', 'Algorithm'], as_index=False)['R(Seeds)'].mean()

# Save algorithm comparison data to CSV
algo_csv_file = os.path.join(output_dir, "ibm_algorithm_comparison_data.csv")
algo_comparison_df.to_csv(algo_csv_file, index=False)
algo_mean_csv_file = os.path.join(output_dir, "ibm_algorithm_comparison_mean_data.csv")
algo_comparison_mean_df.to_csv(algo_mean_csv_file, index=False)

# ----------------------
# Visualization: Different Algorithm Comparison - Bar Plot
# ----------------------
plt.figure(figsize=(16, 12))

colors = ['#0066CC', '#FF4500', '#00CC66']

algo_comparison_mean_df = algo_comparison_df.groupby(['Budget', 'Algorithm'], as_index=False)['R(Seeds)'].mean()

budget_values = sorted(algo_comparison_mean_df["Budget"].unique())
num_budgets = len(budget_values)
bar_width = 0.25

positions = np.arange(num_budgets)

for i, algo in enumerate(algorithms):
    algo_data = algo_comparison_mean_df[algo_comparison_mean_df["Algorithm"] == algo]["R(Seeds)"].values
    
    plt.bar(
        positions + i * bar_width, 
        algo_data, 
        width=bar_width, 
        color=colors[i], 
        label=algo,
        alpha=0.8
    )

plt.xticks(positions + bar_width, [f"{budget}" for budget in budget_values], fontsize=32)

plt.xlabel("Number of Seeds", fontsize=36)
plt.ylabel("R(Seeds)", fontsize=36)
plt.yticks(fontsize=32)

plt.legend(
    loc="upper left", 
    fontsize=32, 
    frameon=True,
    framealpha=0.8
)

plt.tight_layout()
output_file = os.path.join(output_dir, "ibm_algorithm_comparison_barplot.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()




# ----------------------
# 2. Same Algorithm Different Datasets Comparison Experiment
# ----------------------
dataset_comparison_data = []

for network_file in network_files:
    network_path = os.path.join(data_dir, network_file)
    
    try:
        for k in budget_values:
            current_graph = create_network('real', file_path=network_path)
            
            r_seeds_list = []
            for i in range(repeats):
                ibm_problem = IBMProblem(
                    graph=current_graph,
                    budget=k,
                    competitor_seeds=seed_nodes,
                    model_type=assign_model_type,
                    network_type=None,
                    network_params=model_params[assign_model_type],
                    repeats=repeats,
                    algorithm=assign_algo_name,
                    random_state=None
                )
                blocked_nodes = ibm_problem.solve()
                evaluation = ibm_problem.evaluate_blocking_effectiveness(blocked_nodes)
                r_seeds = evaluation['influence_with_blocking']
                r_seeds_list.append(r_seeds)
            
            mean_r_seeds = np.mean(r_seeds_list)
            std_r_seeds = np.std(r_seeds_list)
            network_type = network_file.split('_')[0]
            
            dataset_comparison_data.append({
                "Network Type": network_type,
                "Budget": k,
                "R(Seeds)": round(mean_r_seeds, 1),
                "Std. Dev": round(std_r_seeds, 1)
            })
    except Exception as e:
        pass

dataset_comparison_df = pd.DataFrame(dataset_comparison_data)

dataset_csv_file = os.path.join(output_dir, "ibm_dataset_comparison_data.csv")
dataset_comparison_df.to_csv(dataset_csv_file, index=False)

# ----------------------
# Visualization: Different Datasets Comparison - Heatmap
# ----------------------
plt.figure(figsize=(16, 12))
dataset_pivot = dataset_comparison_df.pivot(
    index="Network Type",
    columns="Budget",
    values="R(Seeds)"
)

dataset_pivot = dataset_pivot.reindex(['RG', 'ER', 'BA', 'WS'])

heatmap = sns.heatmap(
    dataset_pivot,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    linewidths=0.5,
    linecolor="white",
    annot_kws={'size': 32},
    cbar_kws={'label': 'R(Seeds)'}
)

plt.xlabel("Number of Seeds", fontsize=36)
plt.ylabel("Network Type", fontsize=36)
plt.xticks(fontsize=32)
plt.yticks(fontsize=32)
cbar = heatmap.collections[0].colorbar
cbar.ax.set_ylabel('R(Seeds)', fontsize=32)
cbar.ax.tick_params(labelsize=32)
plt.tight_layout()
output_file = os.path.join(output_dir, "ibm_dataset_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()


# ----------------------
# 3. Same Algorithm Same Dataset Different Models Comparison Experiment
# ----------------------
model_comparison_data = []

network_path = os.path.join(data_dir, assign_network_files)
graph = create_network('real', file_path=network_path)

for model in propagation_models:
    for k in budget_values:
        r_seeds_list = []
        for i in range(repeats):
            ibm_problem = IBMProblem(
                graph=graph,
                budget=k,
                competitor_seeds=seed_nodes,
                model_type=model,
                network_type=None,
                network_params=model_params[model],
                repeats=repeats,
                algorithm=assign_algo_name,
                random_state=None
            )
            blocked_nodes = ibm_problem.solve()
            evaluation = ibm_problem.evaluate_blocking_effectiveness(blocked_nodes)
            r_seeds = evaluation['influence_with_blocking']
            r_seeds_list.append(r_seeds)
        
        mean_r_seeds = np.mean(r_seeds_list)
        std_r_seeds = np.std(r_seeds_list)
        
        model_comparison_data.append({
            "Propagation Model": model,
            "Budget": k,
            "R(Seeds)": round(mean_r_seeds, 1),
            "Std. Dev": round(std_r_seeds, 1)
        })

model_comparison_df = pd.DataFrame(model_comparison_data)

model_csv_file = os.path.join(output_dir, "ibm_model_comparison_data.csv")
model_comparison_df.to_csv(model_csv_file, index=False)

# ----------------------
# Visualization: Different Models Comparison
# ----------------------
plt.figure(figsize=(16, 12))
sns.lineplot(
    data=model_comparison_df,
    x="Budget",
    y="R(Seeds)",
    hue="Propagation Model",
    style="Propagation Model",
    markers=True,
    errorbar=('ci', 95),
    linewidth=1.5,
    markersize=5
)
plt.xlabel("Number of Seeds", fontsize=36)
plt.ylabel("R(Seeds)", fontsize=36)
plt.legend(fontsize=32, loc="upper left", frameon=True, framealpha=0.8)
plt.xticks(budget_values, fontsize=32)
min_r_seeds = model_comparison_df["R(Seeds)"].min()
max_r_seeds = model_comparison_df["R(Seeds)"].max()
plt.yticks([min_r_seeds, round((min_r_seeds + max_r_seeds) / 2, 1), max_r_seeds], fontsize=32)
plt.tight_layout()
plt.grid(alpha=0.3)
output_file = os.path.join(output_dir, "ibm_model_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()
