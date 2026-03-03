import numpy as np
import networkx as nx

class SEIRModel:
    """SEIR epidemic model on network with heterogeneous parameters"""
    
    def __init__(self, G, beta_matrix, sigma_matrix, gamma_matrix, initial_exposed=None, initial_infected=None, initial_recovered=None, max_steps=150, random_state=None):
        """
        Initialize SEIR network model with heterogeneous parameters
        
        Parameters:
            G: NetworkX graph object representing the contact network
            beta_matrix: Array of infection rates per node (susceptible -> exposed)
            sigma_matrix: Array of rates from exposed to infectious (exposed -> infected)
            gamma_matrix: Array of recovery rates per node (infected -> recovered)
            initial_exposed: List of initially exposed nodes or None
            initial_infected: List of initially infected nodes or None
            initial_recovered: List of initially recovered nodes or None
            max_steps: Maximum number of simulation steps
            random_state: Random seed for reproducibility
        """
        if not isinstance(G, nx.Graph):
            raise ValueError("G must be a NetworkX Graph object")
        
        self.G = G
        self.N = G.number_of_nodes()
        
        # Ensure parameter matrices have correct shape
        if len(beta_matrix) != self.N:
            raise ValueError(f"beta_matrix must have length {self.N}")
        if len(sigma_matrix) != self.N:
            raise ValueError(f"sigma_matrix must have length {self.N}")
        if len(gamma_matrix) != self.N:
            raise ValueError(f"gamma_matrix must have length {self.N}")
        
        self.beta_matrix = np.array(beta_matrix, dtype=float)
        self.sigma_matrix = np.array(sigma_matrix, dtype=float)
        self.gamma_matrix = np.array(gamma_matrix, dtype=float)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(random_state)
        
        # Node mapping for efficient indexing
        self.nodes = list(G.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        
        # Initialize node states: 0 = Susceptible, 1 = Exposed, 2 = Infected, 3 = Recovered
        self.node_states = np.zeros(self.N, dtype=np.int8)
        
        # Set initial exposed nodes
        if initial_exposed is None:
            initial_exposed = []
        
        for node in initial_exposed:
            if node in self.node_to_idx:
                self.node_states[self.node_to_idx[node]] = 1
        
        # Set initial infected nodes
        if initial_infected is None:
            # Randomly select 1 node to infect if no exposed or infected nodes
            if len(initial_exposed) == 0:
                initial_infected = [self.rng.choice(self.nodes)]
            else:
                initial_infected = []

        
        for node in initial_infected:
            if node in self.node_to_idx:
                self.node_states[self.node_to_idx[node]] = 2
        
        # Set initial recovered nodes
        if initial_recovered is not None:
            for node in initial_recovered:
                if node in self.node_to_idx:
                    self.node_states[self.node_to_idx[node]] = 3
        
       
        self.results = None

    def simulate(self, steps=None):
        """Run simulation for specified steps and return results dictionary.
        
        Parameters:
            steps: Number of steps to run. If None, run for max_steps.
        """
        if not hasattr(self, 'S_history'):
            self.S_history = []
            self.E_history = []
            self.I_history = []
            self.R_history = []
            self.t_history = []
            
            self.t_history.append(0)
            self.S_history.append(np.sum(self.node_states == 0))
            self.E_history.append(np.sum(self.node_states == 1))
            self.I_history.append(np.sum(self.node_states == 2))
            self.R_history.append(np.sum(self.node_states == 3))
        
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
                        if self.node_states[neighbor_idx] == 2:
                            if self.rng.random() < self.beta_matrix[node_idx]:
                                new_states[node_idx] = 1
                                break
                elif current_state == 1:
                    if self.rng.random() < self.sigma_matrix[node_idx]:
                        new_states[node_idx] = 2
                elif current_state == 2:
                    if self.rng.random() < self.gamma_matrix[node_idx]:
                        new_states[node_idx] = 3
            
            self.node_states = new_states
            
            self.t_history.append(step + 1)
            self.S_history.append(np.sum(self.node_states == 0))
            self.E_history.append(np.sum(self.node_states == 1))
            self.I_history.append(np.sum(self.node_states == 2))
            self.R_history.append(np.sum(self.node_states == 3))
        
        t = np.array(self.t_history)
        S = np.array(self.S_history)
        E = np.array(self.E_history)
        I = np.array(self.I_history)
        R = np.array(self.R_history)
        
        E_plus_I = E + I
        
        idx_peak = int(np.argmax(I)) if len(I) > 0 else 0
        peak_info = {
            'idx': idx_peak,
            't': t[idx_peak] if len(t) > idx_peak else 0,
            'I_max': I[idx_peak] if len(I) > idx_peak else 0,
            'S_at_peak': S[idx_peak] if len(S) > idx_peak else 0,
            'E_at_peak': E[idx_peak] if len(E) > idx_peak else 0,
            'R_at_peak': R[idx_peak] if len(R) > idx_peak else 0
        }

        self.results = {
            't': t, 'S': S, 'E': E, 'I': I, 'R': R, 'E_plus_I': E_plus_I,
            'peak': peak_info
        }
        return self.results
    
    def calculate_lambda_eigenvalues(self):
        """Calculate lambda (L') maximum eigenvalue.
        
        The matrix L' is defined as:
        
        L' = [[ -F, B^I A ],
              [  F, -R    ]]
        
        where:
        - F: Incidence rate matrix (sigma)
        - B^I: Infection rate matrix (beta)
        - A: Adjacency matrix
        - R: Recovery rate matrix (gamma)
        
        Returns:
            float: Maximum eigenvalue of L' matrix
        """
        adj_matrix = nx.to_numpy_array(self.G, nodelist=self.nodes)
        N = self.N
        
        active_mask = self.node_states != 3
        
        active_nodes = [i for i, is_active in enumerate(active_mask) if is_active]
        num_active = len(active_nodes)
        
        if num_active == 0:
            return 0.0
        
        A_active = adj_matrix[np.ix_(active_nodes, active_nodes)]
        
        beta_active = self.beta_matrix[active_nodes]
        sigma_active = self.sigma_matrix[active_nodes]
        gamma_active = self.gamma_matrix[active_nodes]
        
        block_00 = -np.diag(sigma_active)
        block_01 = np.diag(beta_active) @ A_active
        block_10 = np.diag(sigma_active)
        block_11 = -np.diag(gamma_active)
        
        L_prime_top = np.hstack((block_00, block_01))
        L_prime_bottom = np.hstack((block_10, block_11))
        L_prime = np.vstack((L_prime_top, L_prime_bottom))
        
        eigenvalues = np.linalg.eigvals(L_prime)
        
        return float(max(abs(eigenvalues)))
    
    def set_node_state(self, nodes, state):
        """Set state for specified nodes.
        
        Parameters:
            nodes: List of nodes to set state for
            state: State to set (0=Susceptible, 1=Exposed, 2=Infected, 3=Recovered)
        """
        for node in nodes:
            if node in self.node_to_idx:
                self.node_states[self.node_to_idx[node]] = state

    def calculate_BI_A_scores(self):
        """Calculate B^I A scores for each node based on infection potential.
        
        Returns:
            dict: B^I A scores for each node
        """
        BI_A_scores = {}
        adj_matrix = nx.to_numpy_array(self.G)
        
        beta = self.beta_matrix
        
        for node in self.nodes:
            node_idx = self.node_to_idx[node]
            bi_a_score = np.sum(beta[node_idx] * adj_matrix[node_idx])
            BI_A_scores[node] = bi_a_score
        
        return BI_A_scores