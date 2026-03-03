"""
Influence Blocking Maximization Problem (IBM)
"""
import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.nets.nets import create_network
from src.models.IC import IndependentCascadeModel
from src.models.LT import LinearThresholdModel

class IBMProblem:
    def __init__(self, graph=None, budget=5, competitor_seeds=None, model_type='IC', 
                 network_type=None, network_params=None, repeats=100, algorithm='greedy', random_state=None):
        """
        Initialize the IBM problem
        
        Args:
            graph: Input graph structure
            budget: Maximum number of nodes to block
            competitor_seeds: Competitor's initial seeds
            model_type: Propagation model type
            network_type: Network type
            network_params: Network parameters
            repeats: Number of simulation runs
            algorithm: Algorithm type
            random_state: Random seed for reproducibility
        """
        if graph is None:
            if network_type is None:
                raise ValueError("graph or network_type must be provided")
            # Add random seed to network parameters if provided
            network_params = network_params or {}
            if random_state is not None:
                network_params['seed'] = random_state
            self.graph = create_network(network_type, **network_params)
        else:
            self.graph = graph

        self.budget = budget
        self.competitor_seeds = competitor_seeds or []
        self.model_type = model_type
        self.repeats = repeats
        self.algorithm = algorithm.lower()
        self.random_state = random_state
        self.model_params = network_params or {}

        if self.algorithm not in ['greedy', 'degree', 'random']:
            raise ValueError(f"Unsupported algorithm type: {algorithm}")

        if self.model_type not in ['IC', 'LT']:
            raise ValueError(f"Unsupported model type: {model_type}")

        self.model_params = network_params or {}
    
    def _create_model(self, graph, seeds=None):
        """
        Create an appropriate propagation model instance based on model type and parameters
        
        Args:
            graph: Graph structure for the model
            seeds: Initial seed node set (optional)
            
        Returns:
            Model instance
        """
        if self.model_type == 'IC':
            p = self.model_params.get('p', 0.1)
            max_steps = self.model_params.get('max_steps', 15)
            random_state = self.model_params.get('random_state', self.random_state)
            return IndependentCascadeModel(graph, p, max_steps=max_steps, random_state=random_state)
        
        elif self.model_type == 'LT':
            thresholds = self.model_params.get('thresholds', None)
            max_steps = self.model_params.get('max_steps', 10)
            random_state = self.model_params.get('random_state', self.random_state)
            return LinearThresholdModel(graph, thresholds=thresholds, max_steps=max_steps, random_state=random_state)
        
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _simulate_propagation(self, seeds, blocked_nodes=None, run_id=0):
        """
        Simulate influence propagation process
        
        Args:
            seeds: List of seed nodes
            blocked_nodes: List of blocked nodes
            run_id: Unique identifier for each simulation run to ensure different random seeds
        
        Returns:
            int: Number of activated nodes
        """
        temp_graph = self.graph.copy()

        if blocked_nodes:
            temp_graph.remove_nodes_from(blocked_nodes)

        valid_seeds = [seed for seed in seeds if seed in temp_graph.nodes()]
        if not valid_seeds:
            return 0

        run_random_state = None
        if self.random_state is not None:
            run_random_state = self.random_state + run_id
        
        model = self._create_model(temp_graph, valid_seeds)
        model.rng = np.random.default_rng(run_random_state)
        
        model.simulate(valid_seeds)
        activated_count = int(np.sum(model.node_states))
        
        return activated_count

    def _calculate_influence(self, blocked_nodes):
        """Calculate expected influence"""
        total_activated = 0

        for run_id in range(self.repeats):
            activated = self._simulate_propagation(self.competitor_seeds, blocked_nodes, run_id=run_id)
            total_activated += activated

        return total_activated / self.repeats
    
    def solve_greedy(self):
        """Solve for optimal blocking nodes using greedy algorithm"""
        valid_competitor_seeds = [seed for seed in self.competitor_seeds if seed in self.graph.nodes()]
        if not valid_competitor_seeds:
            return []

        blocked_nodes = []
        available_nodes = set(self.graph.nodes()) - set(valid_competitor_seeds)

        for _ in range(self.budget):
            if not available_nodes:
                break

            best_node = None
            best_blocking_effect = -1
            current_influence = self._calculate_influence(blocked_nodes)

            for node in available_nodes:
                new_influence = self._calculate_influence(blocked_nodes + [node])
                blocking_effect = current_influence - new_influence

                if blocking_effect > best_blocking_effect:
                    best_blocking_effect = blocking_effect
                    best_node = node

            if best_node is not None:
                blocked_nodes.append(best_node)
                available_nodes.remove(best_node)
            else:
                break

        return blocked_nodes

    def solve_degree(self):
        """Solve for optimal blocking nodes using degree centrality algorithm"""
        valid_competitor_seeds = [seed for seed in self.competitor_seeds if seed in self.graph.nodes()]
        if not valid_competitor_seeds:
            return []

        degree_dict = {node: self.graph.degree(node) for node in self.graph.nodes()}
        available_nodes = {node: degree for node, degree in degree_dict.items() if node not in valid_competitor_seeds}

        sorted_nodes = sorted(available_nodes.items(), key=lambda x: x[1], reverse=True)
        return [node for node, _ in sorted_nodes[:self.budget]]

    def solve_random(self):
        """Select blocking nodes using random algorithm"""
        valid_competitor_seeds = [seed for seed in self.competitor_seeds if seed in self.graph.nodes()]
        if not valid_competitor_seeds:
            return []

        available_nodes = list(set(self.graph.nodes()) - set(valid_competitor_seeds))

        if len(available_nodes) <= self.budget:
            return available_nodes

        rng = np.random.default_rng(None if self.random_state is None else self.random_state + np.random.randint(0, 1000))
        return list(rng.choice(available_nodes, size=self.budget, replace=False))

    def solve(self, **kwargs):
        """Solve IBM problem using specified algorithm"""

        if self.algorithm == 'greedy':
            repeats = kwargs.get('repeats', self.repeats)
            original_repeats = self.repeats
            self.repeats = repeats
            result = self.solve_greedy()
            self.repeats = original_repeats
            return result
        elif self.algorithm == 'degree':
            result = self.solve_degree()
            return result
        elif self.algorithm == 'random':
            result = self.solve_random()
            return result

    def evaluate_blocking_effectiveness(self, blocked_nodes):
        """Evaluate blocking effectiveness"""
        influence_without_blocking = self._calculate_influence([])
        influence_with_blocking = self._calculate_influence(blocked_nodes)
        
        absolute_reduction = max(0, influence_without_blocking - influence_with_blocking)
        relative_reduction = 0
        if influence_without_blocking > 0:
            relative_reduction = max(0, min(absolute_reduction / influence_without_blocking, 1))

        return {
            'influence_without_blocking': influence_without_blocking,
            'influence_with_blocking': influence_with_blocking,
            'absolute_reduction': absolute_reduction,
            'relative_reduction': relative_reduction * 100,
            'blocked_nodes_count': len(blocked_nodes)
        }
