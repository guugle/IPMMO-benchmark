import numpy as np


class IndependentCascadeModel:
    '''Independent Cascade Model'''
    
    def __init__(self, G, p=0.5, max_steps=10, random_state=None):
        '''
        Initialize IC model parameters
        
        Args:
            G: networkx graph object representing the propagation network structure
            p: propagation probability (edge weight, 0 < p ≤ 1), probability of information spreading from one node to its neighbor
            max_steps: maximum propagation steps (to prevent infinite propagation)
            random_state: seed for the random number generator to ensure reproducible experiments
        '''
        self.G = G
        self.N = G.number_of_nodes()
        self.is_directed = G.is_directed()
        self.max_steps = max_steps

        self.nodes = list(G.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.idx_to_node = {i: n for i, n in enumerate(self.nodes)}

        self.node_states = np.zeros(self.N, dtype=np.int8)
        self.default_p = p
        for u, v in self.G.edges():
            if 'weight' not in self.G[u][v]:
                self.G[u][v]['weight'] = p

        self.diffusion_history = []

        self.rng = np.random.default_rng(random_state)

    def reset(self):
        '''Reset model state for multiple simulations'''
        self.node_states.fill(0)
        self.diffusion_history = []

    def _neighbors(self, u_node):
        '''
        Get all neighbors of node u
        (outgoing nodes v for directed graph, all neighbors for undirected graph)
        
        Args:
            u_node: node ID
            
        Returns:
            List of neighbor node IDs
        '''
        return self.G.successors(u_node) if self.is_directed else self.G.neighbors(u_node)

    def simulate(self, seeds):
        '''
        Run information propagation simulation
        Single trial with independent probability
        
        Args:
            seeds: list of initial activated node IDs (seed nodes)
        '''
        self.reset()

        seed_idx = set()
        for s in seeds:
            if s not in self.node_to_idx:
                raise ValueError(f"Seed {s} not in graph nodes.")
            seed_idx.add(self.node_to_idx[s])

        for i in seed_idx:
            self.node_states[i] = 1
        self.diffusion_history.append(set(seed_idx))

        active = set(seed_idx)
        frontier = set(seed_idx)

        for step in range(1, self.max_steps + 1):
            next_frontier = set()

            for u_idx in frontier:
                u_node = self.idx_to_node[u_idx]
                for v_node in self._neighbors(u_node):
                    v_idx = self.node_to_idx[v_node]
                    if self.node_states[v_idx] == 0:
                        prob = self.G[u_node][v_node]['weight']
                        if self.rng.random() < prob:
                            self.node_states[v_idx] = 1
                            next_frontier.add(v_idx)

            self.diffusion_history.append(next_frontier)
            if not next_frontier:
                break

            active |= next_frontier
            frontier = next_frontier

        total_activated = int(self.node_states.sum())
        return total_activated

