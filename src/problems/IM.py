"""
Influence Maximization Problem (IM)
This problem aims to find the optimal set of initial nodes to maximize influence spread in a network
"""

import random
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.IC import IndependentCascadeModel
from src.models.LT import LinearThresholdModel

class IMProblem:
    def __init__(self, graph, budget, propagation_model='IC', model_params=None, random_state=None):
        """
        Initialize IM problem
        
        Args:
            graph: Input graph structure
            budget: Maximum number of nodes to select
            propagation_model: Propagation model to use ('IC', 'LT')
            model_params: Additional parameters for the propagation model
            random_state: Random seed for reproducibility
        """
        self.graph = graph
        self.budget = budget
        self.propagation_model = propagation_model
        self.model_params = model_params if model_params is not None else {}
        self.random_state = random_state
        if random_state is not None and 'random_state' not in self.model_params:
            self.model_params['random_state'] = random_state
        self.node_count = graph.number_of_nodes()
    
    def _create_model(self, seeds=None):
        """
        Create an appropriate propagation model instance based on model type and parameters
        
        Args:
            seeds: Initial seed node set (optional)
            
        Returns:
            Model instance
        """
        if self.propagation_model == 'IC':
            p = self.model_params.get('p', 0.1)
            max_steps = self.model_params.get('max_steps', 15)
            random_state = self.model_params.get('random_state', self.random_state)
            return IndependentCascadeModel(self.graph, p, max_steps=max_steps, random_state=random_state)
        
        elif self.propagation_model == 'LT':
            thresholds = self.model_params.get('thresholds', None)
            max_steps = self.model_params.get('max_steps', 10)
            random_state = self.model_params.get('random_state', self.random_state)
            return LinearThresholdModel(self.graph, thresholds=thresholds, max_steps=max_steps, random_state=random_state)
        
        else:
            raise ValueError(f"Unsupported propagation model: {self.propagation_model}")

    def _evaluate_seeds(self, seeds):
        """
        Evaluate the influence of given seeds using the specified propagation model
        
        Args:
            seeds: Initial seed set
            
        Returns:
            int: Number of affected nodes
        """
        model = self._create_model(seeds)
        
        if self.propagation_model in ['IC', 'LT']:
            total_activated = model.simulate(seeds)
            return total_activated
        
        else:
            raise ValueError(f"Unsupported propagation model: {self.propagation_model}")

    def solve(self, algorithm='greedy'):
        """
        Solve the influence maximization problem
        
        Args:
            algorithm: Algorithm to use ('greedy', 'degree', 'random')
            
        Returns:
            list: Optimal initial node set
        """
        if algorithm == 'greedy':
            return self._greedy_algorithm()
        elif algorithm == 'degree':
            return self._degree_algorithm()
        elif algorithm == 'random':
            return self._random_algorithm()
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

    def _greedy_algorithm(self):
        """
        Greedy algorithm for influence maximization
        Select nodes that maximize marginal gain in influence
        
        Returns:
            list: Optimal initial node set
        """
        seeds = []
        for _ in range(self.budget):
            best_node = -1
            best_influence = 0
            for node in self.graph.nodes():
                if node not in seeds:
                    current_seeds = seeds + [node]
                    influence = self._evaluate_seeds(current_seeds)
                    if influence > best_influence:
                        best_influence = influence
                        best_node = node
            if best_node != -1:
                seeds.append(best_node)
        return seeds
    
    def _degree_algorithm(self):
        """
        Degree-based heuristic algorithm for influence maximization
        Select nodes with highest degrees
        
        Returns:
            list: Initial node set with highest degrees
        """
        degrees = {node: self.graph.degree(node) for node in self.graph.nodes()}
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        return [node for node, _ in sorted_nodes[:self.budget]]
    
    def _random_algorithm(self):
        """
        Random algorithm for influence maximization
        Select nodes randomly
        
        Returns:
            list: Randomly selected initial node set
        """
        import numpy as np
        rng = np.random.default_rng(self.random_state)
        nodes = list(self.graph.nodes())
        return rng.choice(nodes, min(self.budget, len(nodes)), replace=False).tolist()

