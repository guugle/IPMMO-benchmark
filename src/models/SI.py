import numpy as np
import networkx as nx

class SIModel:
    '''SI epidemic model on network'''
    
    def __init__(self, G, beta_matrix, initial_infected=None, max_steps=100, random_state=None):
        '''
        Initialize SI network model parameters
        
        Parameters:
            G: NetworkX graph object representing the contact network
            beta_matrix: Array of infection rates per node (susceptible -> infected)
            initial_infected: List of initially infected nodes or None (randomly select 1 node)
            max_steps: Maximum number of simulation steps
            random_state: Random seed for reproducibility
        '''
        if not isinstance(G, nx.Graph):
            raise ValueError("G must be a NetworkX Graph object")

        self.G = G
        self.N = G.number_of_nodes()
        
        if len(beta_matrix) != self.N:
            raise ValueError(f"beta_matrix must have length {self.N}")
        
        self.beta_matrix = np.array(beta_matrix, dtype=float)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(random_state)
        
        self.nodes = list(G.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        
        self.node_states = np.zeros(self.N, dtype=np.int8)
        
        if initial_infected is None:
            initial_infected = [self.rng.choice(self.nodes)]
        
        for node in initial_infected:
            if node in self.node_to_idx:
                self.node_states[self.node_to_idx[node]] = 1
        
        self.results = None
        
        self.S_history = []
        self.I_history = []
        self.t_history = []
        
        self.t_history.append(0)
        self.S_history.append(np.sum(self.node_states == 0))
        self.I_history.append(np.sum(self.node_states == 1))
    
    def simulate(self, steps=None):
        '''Run simulation for specified steps and return results dictionary.
        
        Parameters:
            steps: Number of steps to run. If None, run for max_steps.
        '''
        start_step = len(self.t_history) - 1
        end_step = len(self.t_history) + (steps if steps is not None else self.max_steps)
        
        for step in range(start_step, end_step):
            new_states = self.node_states.copy()
            
            for node in self.nodes:
                node_idx = self.node_to_idx[node]
                current_state = self.node_states[node_idx]
                
                if current_state == 0:
                    for neighbor in self.G.neighbors(node):
                        neighbor_idx = self.node_to_idx[neighbor]
                        if self.node_states[neighbor_idx] == 1:
                            if self.rng.random() < self.beta_matrix[node_idx]:
                                new_states[node_idx] = 1
                                break
            
            self.node_states = new_states
            
            self.t_history.append(step + 1)
            self.S_history.append(np.sum(self.node_states == 0))
            self.I_history.append(np.sum(self.node_states == 1))
        
        t = np.array(self.t_history)
        S = np.array(self.S_history)
        I = np.array(self.I_history)
        
        self.results = {
            't': t,
            'S': S,
            'I': I
        }
        
        return self.results
    
    def calculate_ngm_r0(self):
        '''Calculate R0 using Next-Generation Matrix (NGM) approach
        
        Returns:
            float: Maximum eigenvalue of NGM (basic reproduction number R0)
        '''
        adj_matrix = nx.to_numpy_array(self.G, nodelist=self.nodes)
        
        ngm = np.diag(self.beta_matrix) @ adj_matrix
        
        eigenvalues = np.linalg.eigvals(ngm)
        
        return float(max(abs(eigenvalues)))
    
    def set_node_state(self, nodes, state):
        '''Set state for specified nodes.
        
        Parameters:
            nodes: List of nodes to set state for
            state: State to set (0=Susceptible, 1=Infected)
        '''
        for node in nodes:
            if node in self.node_to_idx:
                self.node_states[self.node_to_idx[node]] = state
    
    def calculate_BI_A_scores(self):
        '''Calculate B^I A scores for each node based on infection potential.
        
        Returns:
            dict: B^I A scores for each node
        '''
        BI_A_scores = {}
        adj_matrix = nx.to_numpy_array(self.G)
        
        beta = self.beta_matrix
        
        for node in self.nodes:
            node_idx = self.node_to_idx[node]
            bi_a_score = np.sum(beta[node_idx] * adj_matrix[node_idx])
            BI_A_scores[node] = bi_a_score
        
        return BI_A_scores
    
    def calculate_lambda_eigenvalues(self):
        '''Calculate lambda (L') maximum eigenvalue.
        
        Returns:
            float: Maximum eigenvalue of L' matrix
        '''
        adj_matrix = nx.to_numpy_array(self.G, nodelist=self.nodes)
        N = self.N
        
        active_mask = self.node_states != 2
        
        active_nodes = [i for i, is_active in enumerate(active_mask) if is_active]
        num_active = len(active_nodes)
        
        if num_active == 0:
            return 0.0
        
        A_active = adj_matrix[np.ix_(active_nodes, active_nodes)]
        
        beta_active = self.beta_matrix[active_nodes]
        
        L_prime = np.diag(beta_active) @ A_active
        
        eigenvalues = np.linalg.eigvals(L_prime)
        
        return float(max(abs(eigenvalues)))

