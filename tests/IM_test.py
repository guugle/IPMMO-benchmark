import os
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns
import numpy as np
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.nets.nets import create_network
from src.problems.IM import IMProblem

data_dir = os.path.join(project_root, 'data', 'csv')
output_dir = os.path.join(os.path.dirname(__file__), 'output')


# ----------------------
# Parameter Setup
# ----------------------
budget_values = [5, 10, 15, 20]
algorithms = ["greedy", "degree", "random"]
propagation_models = ['IC', 'LT']
model_params = {
    'IC': {'p': 0.1, 'max_steps': 15},
    'LT': {'thresholds': None},
}
network_files = [
    'RG_network_100.csv',
    'ER_network_100.csv',
    'BA_network_100.csv',
    'WS_network_100.csv'
]
repeats = 10
random_state = 42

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
        im_problem = IMProblem(graph, k, assign_model_type, model_params[assign_model_type], random_state=random_state)
        
        for _ in range(repeats):
            seed_nodes = im_problem.solve(algorithm=algo)
            spread = im_problem._evaluate_seeds(seed_nodes)
            
            algo_comparison_data.append({
                "Algorithm": algo,
                "k": k,
                "Influence Spread": spread
            })

algo_comparison_df = pd.DataFrame(algo_comparison_data)
algo_comparison_mean_df = algo_comparison_df.groupby(['k', 'Algorithm'], as_index=False)['Influence Spread'].mean()

# Save algorithm comparison data to CSV
algo_csv_file = os.path.join(output_dir, "im_algorithm_comparison_data.csv")
algo_comparison_df.to_csv(algo_csv_file, index=False)
algo_mean_csv_file = os.path.join(output_dir, "im_algorithm_comparison_mean_data.csv")
algo_comparison_mean_df.to_csv(algo_mean_csv_file, index=False)


# ----------------------
# Visualization: Different Algorithms Comparison - Bar Plot
# ----------------------
plt.figure(figsize=(16, 12))
colors = ['#0066CC', '#FF4500', '#00CC66']

algo_comparison_mean_df = algo_comparison_df.groupby(['k', 'Algorithm'], as_index=False)['Influence Spread'].mean()

k_values = sorted(algo_comparison_mean_df["k"].unique())
num_k = len(k_values)
bar_width = 0.25

positions = np.arange(num_k)

for i, algo in enumerate(algorithms):
    algo_data = algo_comparison_mean_df[algo_comparison_mean_df["Algorithm"] == algo]["Influence Spread"].values
    
    plt.bar(
        positions + i * bar_width, 
        algo_data, 
        width=bar_width, 
        color=colors[i], 
        label=algo,
        alpha=0.8
    )

plt.xticks(positions + bar_width, [f"{k}" for k in k_values], fontsize=32)
plt.xlabel("Seed Set Size", fontsize=36)
plt.ylabel("Influence Spread", fontsize=36)
plt.yticks(fontsize=32)
plt.legend(
    loc="upper left", 
    fontsize=32, 
    frameon=True, 
    framealpha=0.8
)
plt.tight_layout()
output_file = os.path.join(output_dir, "im_algorithm_comparison_barplot.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()


# ----------------------
# 2. Same Algorithm Different Datasets Comparison Experiment
# ----------------------
dataset_comparison_data = []

for network_file in network_files:
    network_path = os.path.join(data_dir, network_file)
    
    try:
        current_graph = create_network('real', file_path=network_path)
        
        for k in budget_values:
            im_problem = IMProblem(current_graph, k, assign_model_type, model_params[assign_model_type], random_state=random_state)
            
            spreads = []
            for _ in range(repeats):
                seed_nodes = im_problem.solve(algorithm=assign_algo_name)
                spread = im_problem._evaluate_seeds(seed_nodes)
                spreads.append(spread)
            
            mean_spread = np.mean(spreads)
            std_spread = np.std(spreads)
            
            network_type = network_file.split('_')[0]
            
            dataset_comparison_data.append({
                "Network Type": network_type,
                "k": k,
                "Influence Spread": int(mean_spread),
                "Std. Dev": round(std_spread, 1)
            })
    except Exception as e:
        print(f"Error processing network file {network_file}: {str(e)}")

dataset_comparison_df = pd.DataFrame(dataset_comparison_data)

dataset_csv_file = os.path.join(output_dir, "im_dataset_comparison_data.csv")
dataset_comparison_df.to_csv(dataset_csv_file, index=False)


# ----------------------
# Visualization: Different Datasets Comparison - Heatmap
# ----------------------
plt.figure(figsize=(16, 12))
dataset_pivot = dataset_comparison_df.pivot(
    index="Network Type", 
    columns="k", 
    values="Influence Spread"
)

dataset_pivot = dataset_pivot.reindex(['RG', 'ER', 'BA', 'WS'])

heatmap = sns.heatmap(
    dataset_pivot,
    annot=True,
    fmt=".0f",
    cmap="YlOrRd",
    linewidths=0.5,
    linecolor="white",
    annot_kws={'size': 32},
    cbar_kws={'label': 'Influence Spread'}
)

plt.xlabel("Seed Set Size", fontsize=36)
plt.ylabel("Network Type", fontsize=36)
plt.xticks(fontsize=32)
plt.yticks(fontsize=32)
cbar = heatmap.collections[0].colorbar
cbar.ax.set_ylabel('Influence Spread', fontsize=32)
cbar.ax.tick_params(labelsize=32)
plt.tight_layout()
output_file = os.path.join(output_dir, "im_dataset_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()


# ----------------------
# 3. Same Algorithm Same Dataset Different Models Comparison Experiment
# ----------------------
model_comparison_data = []

graph = create_network('real', file_path=network_path)

for model in propagation_models:
    for k in budget_values:
        im_problem = IMProblem(graph, k, model, model_params[model], random_state=random_state)
        
        for i in range(repeats):
            seed_nodes = im_problem.solve(algorithm=assign_algo_name)
            spread = im_problem._evaluate_seeds(seed_nodes)
            
            model_comparison_data.append({
                "Propagation Model": model,
                "k": k,
                "Influence Spread": spread
            })

model_comparison_df = pd.DataFrame(model_comparison_data)
model_comparison_mean_df = model_comparison_df.groupby(['k', 'Propagation Model'], as_index=False)['Influence Spread'].mean()

model_csv_file = os.path.join(output_dir, "im_model_comparison_data.csv")
model_comparison_df.to_csv(model_csv_file, index=False)
model_mean_csv_file = os.path.join(output_dir, "im_model_comparison_mean_data.csv")
model_comparison_mean_df.to_csv(model_mean_csv_file, index=False)


# ----------------------
# Visualization: Different Models Comparison
# ----------------------
plt.figure(figsize=(16, 12))
sns.lineplot(
    data=model_comparison_df,
    x="k",
    y="Influence Spread",
    hue="Propagation Model",
    style="Propagation Model",
    markers=True,
    errorbar=('ci', 95),
    linewidth=1.5,
    markersize=5,
    palette=['#0066CC', '#FF4500']
)
plt.xlabel("Seed Set Size", fontsize=36)
plt.ylabel("Influence Spread", fontsize=36)
plt.legend(fontsize=32, loc="upper left", frameon=True, framealpha=0.8)
plt.xticks(budget_values, fontsize=32)
min_spread = model_comparison_df["Influence Spread"].min()
max_spread = model_comparison_df["Influence Spread"].max()
plt.yticks([min_spread, int((min_spread + max_spread) / 2), max_spread], fontsize=32)
plt.tight_layout()
plt.grid(alpha=0.3)
output_file = os.path.join(output_dir, "im_model_comparison.svg")
plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
plt.close()

