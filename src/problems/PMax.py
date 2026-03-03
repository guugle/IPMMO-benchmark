import os
import sys
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
import networkx as nx
from src.models.SEIR import SEIRModel

class PropagationMaximization:
    """Propagation maximization problem with SEIR model"""
    
    def __init__(self, G, random_state=None):
        """
        Initialize propagation maximization problem.
        
        Parameters:
            G: NetworkX graph object representing the contact network
            random_state: Random seed for reproducibility
        """
        self.G = G.copy() 
        self.original_G = G.copy() 
        self.rng = np.random.default_rng(random_state)
        
        self.B = None
        self.F = None
        self.R = None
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
    
    def select_edges_random(self, k=10):
        """Randomly select k edges to add.
        
        Parameters:
            k: Number of edges to add
        
        Returns:
            list: List of edges to add (each edge is a tuple of two nodes)
        """
        all_nodes = list(self.G.nodes())
        possible_edges = []
        
        for i in range(len(all_nodes)):
            for j in range(i+1, len(all_nodes)):
                u, v = all_nodes[i], all_nodes[j]
                if not self.G.has_edge(u, v):
                    possible_edges.append((u, v))
        
        if len(possible_edges) < k:
            k = len(possible_edges)
        
        selected_edges = self.rng.choice(possible_edges, size=k, replace=False)
        return [tuple(edge) for edge in selected_edges]
    
    def select_edges_greedy_degree(self, k=10):
        """Greedy algorithm to select k edges to add based on degree centrality.
        
        Parameters:
            k: Number of edges to add
        
        Returns:
            list: List of edges to add (each edge is a tuple of two nodes)
        """
        degree_centrality = dict(self.G.degree())
        
        all_nodes = list(self.G.nodes())
        possible_edges = []
        
        for i in range(len(all_nodes)):
            for j in range(i+1, len(all_nodes)):
                u, v = all_nodes[i], all_nodes[j]
                if not self.G.has_edge(u, v):
                    score = degree_centrality[u] + degree_centrality[v]
                    possible_edges.append((score, u, v))
        
        possible_edges.sort(reverse=True, key=lambda x: x[0])
        
        selected_edges = [(u, v) for _, u, v in possible_edges[:k]]
        return selected_edges
    
    def select_edges_heuristic_BI_A(self, k=10):
        """Heuristic algorithm to select k edges to add based on B^I A scores.
        
        Parameters:
            k: Number of edges to add
        
        Returns:
            list: List of edges to add (each edge is a tuple of two nodes)
        """
        BI_A_dict = self.seir_model.calculate_BI_A_scores()
        
        all_nodes = list(self.G.nodes())
        possible_edges = []
        
        for i in range(len(all_nodes)):
            for j in range(i+1, len(all_nodes)):
                u, v = all_nodes[i], all_nodes[j]
                if not self.G.has_edge(u, v):
                    score = BI_A_dict[u] + BI_A_dict[v]
                    possible_edges.append((score, u, v))
        
        possible_edges.sort(reverse=True, key=lambda x: x[0])
        
        selected_edges = [(u, v) for _, u, v in possible_edges[:k]]
        return selected_edges
    
    def apply_intervention(self, edges):
        """Apply intervention by adding selected edges to the graph.
        
        Parameters:
            edges: List of edges to add (each edge is a tuple of two nodes)
        """
        for u, v in edges:
            self.G.add_edge(u, v)
    
    def calculate_lambda_eigenvalues(self):
        """Calculate lambda (L') maximum eigenvalue using NGM method.
        
        Returns:
            float: Maximum eigenvalue of L' matrix
        """
        return self.seir_model.calculate_lambda_eigenvalues()
    
    def run_intervention_experiment(self, initial_infected=None, steps_before=5, steps_after=50, budget=10):
        """Run complete intervention experiment.
        
        Parameters:
            initial_infected: List of initially infected nodes
            steps_before: Steps to run before intervention
            steps_after: Steps to run after intervention
            budget: Number of edges to add (default: 10)
        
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
        
        def run_strategy(strategy_name, edge_selection_func):
            """Run a single intervention strategy with a fresh SEIR model.
            
            Parameters:
                strategy_name: Name of the strategy
                edge_selection_func: Function to select edges for intervention
                
            Returns:
                dict: Results for this strategy
            """
            G_copy = self.original_G.copy()
            
            model = SEIRModel(
                G=G_copy,
                beta_matrix=self.B,
                sigma_matrix=self.F,
                gamma_matrix=self.R,
                initial_infected=initial_infected,
                random_state=self.rng.integers(0, 1000)
            )
            
            model.simulate(steps=steps_before)
            
            selected_edges = edge_selection_func(k=budget)
            
            G_with_edges = G_copy.copy()
            for u, v in selected_edges:
                G_with_edges.add_edge(u, v)
            
            model_with_edges = SEIRModel(
                G=G_with_edges,
                beta_matrix=self.B,
                sigma_matrix=self.F,
                gamma_matrix=self.R,
                initial_infected=initial_infected,
                random_state=self.rng.integers(0, 1000)
            )
            
            model_with_edges.simulate(steps=steps_before)
            
            r0_after = model_with_edges.calculate_lambda_eigenvalues()
            
            model_with_edges.simulate(steps=steps_after)
            
            return {
                'edges': selected_edges,
                'r0_after': r0_after,
                'simulation_results': model_with_edges.results
            }
        
        results['strategies']['random'] = run_strategy('random', self.select_edges_random)
        results['strategies']['greedy_degree'] = run_strategy('greedy_degree', self.select_edges_greedy_degree)
        results['strategies']['heuristic_PiI'] = run_strategy('heuristic_PiI', self.select_edges_heuristic_BI_A)
        
        return results
    
    def compare_strategies(self, results):
        """Compare intervention strategies based on R0 increase.
        
        Parameters:
            results: Results from run_intervention_experiment
        
        Returns:
            dict: Comparison results
        """
        comparisons = {}
        r0_before = results['r0_before']
        
        for strategy_name, strategy_results in results['strategies'].items():
            r0_after = strategy_results['r0_after']
            r0_increase = r0_after - r0_before
            r0_increase_percent = (r0_increase / r0_before) * 100 if r0_before > 0 else 0
            
            comparisons[strategy_name] = {
                'edges': strategy_results['edges'],
                'r0_before': r0_before,
                'r0_after': r0_after,
                'r0_increase': r0_increase,
                'r0_increase_percent': r0_increase_percent
            }
        
        return comparisons