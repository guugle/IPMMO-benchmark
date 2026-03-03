import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.nets.nets import create_network
from src.problems.PMax import PropagationMaximization

output_dir = os.path.join(os.path.dirname(__file__), 'output')
os.makedirs(output_dir, exist_ok=True)
data_dir = os.path.join(project_root, 'data', 'csv')
assign_network_files = 'WS_network_100.csv'
random_state = 42
initial_infected = [20]
steps_before = 5
steps_after = 50
repeats = 5
algorithms = {
    'random': 'Random',
    'greedy_degree': 'greedy',
    'heuristic_PiI': 'heuristic'
}
budget_values = [10, 20, 30, 40]

network_path = os.path.join(data_dir, assign_network_files)
G = create_network('real', file_path=network_path)
algorithm_results = {
    'budget': [],
    'algorithm': [],
    'lambda_before': [],
    'lambda_after': []
}

for budget in budget_values:
    for algo_name in algorithms:
        for rep in range(repeats):
            pm = PropagationMaximization(G, random_state=random_state + rep)
            results = pm.run_intervention_experiment(
                initial_infected=initial_infected,
                steps_before=steps_before,
                steps_after=steps_after,
                budget=budget
            )
            comparisons = pm.compare_strategies(results)
            algo_results = comparisons[algo_name]
            lambda_before = results['r0_before']
            lambda_after = algo_results['r0_after']
            algorithm_results['budget'].append(budget)
            algorithm_results['algorithm'].append(algorithms[algo_name])
            algorithm_results['lambda_before'].append(lambda_before)
            algorithm_results['lambda_after'].append(lambda_after)

algorithm_results_df = pd.DataFrame(algorithm_results)
avg_results = algorithm_results_df.groupby(['budget', 'algorithm']).agg({
    'lambda_before': 'mean',
    'lambda_after': 'mean'
}).reset_index()


# ----------------------
# Visualization: Algorithm Comparison
# ----------------------

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.5)
colors = ['#0066CC', '#FF4500', '#00CC66']

long_results = algorithm_results_df.melt(
    id_vars=['budget', 'algorithm'],
    value_vars=['lambda_before', 'lambda_after'],
    var_name='intervention',
    value_name='lambda_value'
)
long_results['intervention'] = long_results['intervention'].map({
    'lambda_before': 'Before Intervention',
    'lambda_after': 'After Intervention'
})

for algo_name, algo_full in algorithms.items():
    algo_data = long_results[long_results['algorithm'] == algo_full]
    plt.figure(figsize=(12, 8))
    sns.lineplot(
        x='budget',
        y='lambda_value',
        hue='intervention',
        style='intervention',
        style_order=['Before Intervention', 'After Intervention'],
        data=algo_data,
        palette=[colors[list(algorithms.values()).index(algo_full)], colors[list(algorithms.values()).index(algo_full)]],
        markers=True,
        marker='o',
        markersize=8,
        linewidth=2,
        errorbar=None,
        dashes=[(2, 2), []]
    )
    plt.xlabel("Budget (Number of Edges Added)", fontsize=36)
    plt.ylabel(r"$\lambda(L^\prime)$", fontsize=36)
    plt.xticks(budget_values, fontsize=32)
    plt.ylim(0.570, 0.685)
    plt.yticks([0.570, 0.600, 0.630, 0.660, 0.685], fontsize=32)
    plt.legend(fontsize=32, loc="upper left", frameon=True, framealpha=0.8, bbox_to_anchor=(0, 0.95))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_file = os.path.join(output_dir, f'pmax_lambda_comparison_{algo_name}.svg')
    plt.savefig(output_file, format="svg", bbox_inches='tight', pad_inches=0.05)
    plt.close()

# ----------------------
# Plot Only E+I Curves for All Three Algorithms
# ----------------------

budget = 10

algorithm_e_plus_i_data = {}
for algo_name in algorithms:
    algo_e_plus_i_list = []
    for rep in range(repeats):
        pm = PropagationMaximization(G, random_state=random_state + rep)
        results = pm.run_intervention_experiment(
            initial_infected=initial_infected,
            steps_before=steps_before,
            steps_after=steps_after,
            budget=budget
        )
        if algo_name in results['strategies']:
            strategy_results = results['strategies'][algo_name]
            sim_results = strategy_results['simulation_results']
            algo_e_plus_i_list.append(sim_results)
    if algo_e_plus_i_list:
        best_e_plus_i = algo_e_plus_i_list[0]
        algorithm_e_plus_i_data[algo_name] = best_e_plus_i

e_plus_i_csv_data = []
for algo_name, e_plus_i_data in algorithm_e_plus_i_data.items():
    algo_full = algorithms[algo_name]
    for t, e_plus_i in zip(e_plus_i_data['t'], e_plus_i_data['E_plus_I']):
        e_plus_i_csv_data.append({
            'time_step': t,
            'algorithm': algo_full,
            'E_plus_I': e_plus_i,
            'budget': budget
        })

e_plus_i_df = pd.DataFrame(e_plus_i_csv_data)
e_plus_i_csv_file = os.path.join(output_dir, f'pmax_three_algorithms_e_plus_i_comparison_budget_{budget}.csv')
e_plus_i_df.to_csv(e_plus_i_csv_file, index=False)

plt.figure(figsize=(12, 8))
algo_colors = {
    'random': '#0066CC',
    'greedy_degree': '#FF4500',
    'heuristic_PiI': '#00CC66'
}

for algo_name, e_plus_i_data in algorithm_e_plus_i_data.items():
    plt.plot(e_plus_i_data['t'], e_plus_i_data['E_plus_I'], 
             label=f'{algorithms[algo_name]}', 
             color=algo_colors[algo_name],
             linewidth=2,
             marker='o',
             markersize=4,
             alpha=0.8)

plt.xlabel('Time Steps', fontsize=36)
plt.ylabel('Exposed + Infected Nodes', fontsize=36)
plt.legend(fontsize=32, loc='upper left', frameon=True, framealpha=0.8, bbox_to_anchor=(0, 0.95))
plt.xticks(fontsize=32)
plt.ylim(0.570, 0.685)
plt.yticks([0.570, 0.600, 0.630, 0.660, 0.685], fontsize=32)
plt.grid(True, alpha=0.3)
plt.tight_layout()
ep_comparison_file = os.path.join(output_dir, f'pmax_three_algorithms_e_plus_i_comparison_budget_{budget}.svg')
plt.savefig(ep_comparison_file, format='svg', bbox_inches='tight', pad_inches=0.05)
plt.close()

raw_output_file = os.path.join(output_dir, 'pmax_raw_results.csv')
algorithm_results_df.to_csv(raw_output_file, index=False)
avg_output_file = os.path.join(output_dir, 'pmax_avg_results.csv')
avg_results.to_csv(avg_output_file, index=False)

