import os
import sys
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
import networkx as nx
from src.models.SEIR import SEIRModel

class PropagationMinimization:
    """Propagation minimization problem with SEIR model"""
    
    def __init__(self, G, random_state=None):
        """
        Initialize propagation minimization problem.
        
        Parameters:
            G: NetworkX graph object representing the contact network
            random_state: Random seed for reproducibility
        """
        self.G = G
        self.rng = np.random.default_rng(random_state)
        
        self.B = None  # Infection rates (beta)
        self.F = None  # Incidence rates (sigma)
        self.R = None  # Recovery rates (gamma)
        self.seir_model = None
    
    def generate_parameters(self):
        """Generate heterogeneous parameters for the network nodes."""
        N = self.G.number_of_nodes()
        self.B = self.rng.normal(loc=0.3, scale=0.05, size=N)
        self.B = np.clip(self.B, 0, 1)
        
        self.F = self.rng.normal(loc=0.1, scale=0.05, size=N)
        self.F = np.clip(self.F, 0, 1)
        
        self.R = self.rng.normal(loc=0.2, scale=0.05, size=N)
        self.R = np.clip(self.R, 0, 1)
    
    def run_initial_simulation(self, initial_infected=None, steps=5):
        """Run initial simulation from t=0 to t=steps.
        
        Parameters:
            initial_infected: List of initially infected nodes
            steps: Number of steps to run
        """
        self.seir_model = SEIRModel(
            G=self.G,
            beta_matrix=self.B,
            sigma_matrix=self.F,
            gamma_matrix=self.R,
            initial_infected=initial_infected,
            random_state=self.rng.integers(0, 1000)
        )
        
        self.seir_model.simulate(steps=steps)
    
    def select_nodes_random(self, k=5):
        """Randomly select k nodes.
        
        Parameters:
            k: Number of nodes to select
        
        Returns:
            list: Selected nodes
        """
        return self.rng.choice(self.G.nodes(), size=k, replace=False)
    
    def select_nodes_greedy_degree(self, k=5):
        """Greedy algorithm to select k nodes with highest degree centrality.
        
        Parameters:
            k: Number of nodes to select
        
        Returns:
            list: Selected nodes
        """
        degree_centrality = self.G.degree()
        sorted_nodes = sorted(degree_centrality, key=lambda x: x[1], reverse=True)
        return [node for node, degree in sorted_nodes[:k]]

    def select_nodes_heuristic_BI_A(self, k=5):
        """Heuristic algorithm to select k nodes with highest B^I A scores.
        
        Parameters:
            k: Number of nodes to select
        
        Returns:
            list: Selected nodes
        """
        BI_A_dict = self.seir_model.calculate_BI_A_scores()
        sorted_nodes = sorted(BI_A_dict.items(), key=lambda x: x[1], reverse=True)
        return [node for node, score in sorted_nodes[:k]]
    
    def apply_intervention(self, nodes, state=3):
        """Apply intervention by setting selected nodes to specified state.
        
        Parameters:
            nodes: List of nodes to intervene on
            state: State to set (3=Recovered, immune to infection)
        """
        self.seir_model.set_node_state(nodes, state)
    
    def calculate_lambda_eigenvalues(self):
        """Calculate lambda (L') maximum eigenvalue using NGM method.
        
        Returns:
            float: Maximum eigenvalue of L' matrix
        """
        return self.seir_model.calculate_lambda_eigenvalues()
    
    def run_intervention_experiment(self, initial_infected=None, steps_before=5, steps_after=50, budget=5):
        """Run complete intervention experiment.
        
        Parameters:
            initial_infected: List of initially infected nodes
            steps_before: Steps to run before intervention
            steps_after: Steps to run after intervention
            budget: Number of nodes to intervene on (default: 5)
        
        Returns:
            dict: Results of the experiment
        """
        self.generate_parameters()
        
        self.run_initial_simulation(initial_infected=initial_infected, steps=steps_before)
        
        r0_before = self.calculate_lambda_eigenvalues()
        
        results = {
            'r0_before': r0_before,
            'strategies': {}
        }
        
        def run_strategy(strategy_name, node_selection_func):
            """Run a single intervention strategy with a fresh SEIR model.
            
            Parameters:
                strategy_name: Name of the strategy
                node_selection_func: Function to select nodes for intervention
                
            Returns:
                dict: Results for this strategy
            """
            model = SEIRModel(
                G=self.G,
                beta_matrix=self.B,
                sigma_matrix=self.F,
                gamma_matrix=self.R,
                initial_infected=initial_infected,
                random_state=self.rng.integers(0, 1000)
            )
            
            model.simulate(steps=steps_before)
            
            selected_nodes = node_selection_func(k=budget)
            
            for node in selected_nodes:
                if node in model.node_to_idx:
                    model.node_states[model.node_to_idx[node]] = 3
            
            r0_after = model.calculate_lambda_eigenvalues()
            
            model.simulate(steps=steps_after)
            
            return {
                'nodes': selected_nodes,
                'r0_after': r0_after,
                'simulation_results': model.results
            }
        
        results['strategies']['random'] = run_strategy('random', self.select_nodes_random)
        results['strategies']['greedy_degree'] = run_strategy('greedy_degree', self.select_nodes_greedy_degree)
        results['strategies']['heuristic_PiI'] = run_strategy('heuristic_PiI', self.select_nodes_heuristic_BI_A)
        
        return results
    
    def compare_strategies(self, results):
        """Compare intervention strategies based on R0 reduction.
        
        Parameters:
            results: Results from run_intervention_experiment
        
        Returns:
            dict: Comparison results
        """
        comparisons = {}
        r0_before = results['r0_before']
        
        for strategy_name, strategy_results in results['strategies'].items():
            r0_after = strategy_results['r0_after']
            r0_reduction = r0_before - r0_after
            r0_reduction_percent = (r0_reduction / r0_before) * 100 if r0_before > 0 else 0
            
            comparisons[strategy_name] = {
                'nodes': strategy_results['nodes'],
                'r0_before': r0_before,
                'r0_after': r0_after,
                'r0_reduction': r0_reduction,
                'r0_reduction_percent': r0_reduction_percent
            }
        
        return comparisons
