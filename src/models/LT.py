import numpy as np


class LinearThresholdModel:
    '''Linear Threshold Model'''
    
    def __init__(self, G, thresholds=None, max_steps=10, normalize=True, random_state=None):
        '''
        Initialize LT model parameters
        
        Args:
            G: networkx graph object representing the propagation network structure
            thresholds: activation threshold array for each node (0 < threshold ≤ 1), randomly generated if None
            max_steps: maximum propagation steps (to prevent infinite propagation)
            normalize: whether to normalize edge weights (ensure sum of incoming edge weights for each node is 1)
            random_state: seed for the random number generator to ensure reproducible experiments
        '''
        self.G = G
        self.N = G.number_of_nodes()  # Number of nodes
        self.is_directed = G.is_directed()
        self.max_steps = max_steps
        
        self.nodes = list(G.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.idx_to_node = {i: n for i, n in enumerate(self.nodes)}

        self.rng = np.random.default_rng(random_state)

        # Thresholds
        if thresholds is None:
            eps = 1e-9
            self.thresholds = self.rng.uniform(eps, 1.0, self.N)
        else:
            self.thresholds = np.asarray(thresholds, dtype=float)
            assert len(self.thresholds) == self.N, "Number of thresholds must match number of nodes"
            assert np.all((self.thresholds > 0) & (self.thresholds <= 1)), "Thresholds must be in (0,1] range"

        # Edge weight processing
        if normalize:
            self._normalize_incoming_weights()
        else:
            if self.is_directed:
                for u, v in self.G.edges():
                    if 'weight' not in self.G[u][v]:
                        self.G[u][v]['weight'] = 1.0
            else:
                for u, v in self.G.edges():
                    if 'weight' not in self.G[u][v]:
                        self.G[u][v]['weight'] = 1.0

        self.node_states = np.zeros(self.N, dtype=np.int8)

        self.diffusion_history = []

    def _neighbors(self, v_node):
        '''
        Get all neighbors of node v
        (incoming neighbors u for directed graph (u → v), all neighbors for undirected graph)
        
        Args:
            v_node: node ID
            
        Returns:
            List of neighbor node IDs
        '''
        if self.is_directed:
            return self.G.predecessors(v_node)
        else:
            return self.G.neighbors(v_node)

    def _normalize_incoming_weights(self):
        '''Normalize weights of each edge'''
        for v in self.G.nodes():
            if self.is_directed:
                in_edges = list(self.G.in_edges(v, data=True))
            else:
                in_edges = [(u, v, self.G[u][v]) for u in self.G.neighbors(v)]
            if not in_edges:
                continue
            weights = [d.get('weight', 1.0) for (_, _, d) in in_edges]
            total = sum(weights)
            if total == 0:
                k = len(in_edges)
                for (u, _, _) in in_edges:
                    self.G[u][v]['weight'] = 1.0 / k
            else:
                for i, (u, _, d) in enumerate(in_edges):
                    self.G[u][v]['weight'] = weights[i] / total

    def reset(self):
        '''Reset simulation state'''
        self.node_states.fill(0)
        self.diffusion_history = []

    def simulate(self, seeds):
        '''
        Run information propagation simulation
        
        Args:
            seeds: list of initial activated node IDs (seed nodes)
        '''

        self.reset()
        seed_idx = set()
        for s in seeds:
            if s not in self.node_to_idx:
                raise ValueError(f"Seed {s} not in graph nodes")
            seed_idx.add(self.node_to_idx[s])

        for i in seed_idx:
            self.node_states[i] = 1
        self.diffusion_history.append(set(seed_idx))

        for step in range(1, self.max_steps + 1):
            next_activated = set()

            for v_idx in range(self.N):
                if self.node_states[v_idx] == 1:
                    continue
                v_node = self.idx_to_node[v_idx]
                influence = 0.0
                for u_node in self._neighbors(v_node):
                    u_idx = self.node_to_idx[u_node]
                    if self.node_states[u_idx] == 1:
                        influence += self.G[u_node][v_node]['weight']
                if influence >= self.thresholds[v_idx]:
                    next_activated.add(v_idx)

            for v_idx in next_activated:
                self.node_states[v_idx] = 1

            self.diffusion_history.append(next_activated)

            if not next_activated:
                break

        total_activated = int(self.node_states.sum())
        return total_activated

