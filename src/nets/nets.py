# -*- coding: utf-8 -*-
import networkx as nx
from io import StringIO

# Regular Network
def _create_regular_network(n, k, seed=None):
    return nx.random_regular_graph(k, n, seed=seed)

# Small World Network
def _create_small_world_network(n, k, p_network, seed=None):
    return nx.watts_strogatz_graph(n, k, p_network, seed=seed)

# Scale-Free Network
def _create_scale_free_network(n, m, seed=None):
    return nx.barabasi_albert_graph(n, m, seed=seed)

# Random Network
def _create_random_network(n, p, m, seed=None):
    if p >0:#G(n, p)
        G = nx.erdos_renyi_graph(n, p, seed=seed)
    elif m > 0: #G(n, m)
        G = nx.gnm_random_graph(n, m, seed=seed)
    else:
        raise ValueError("Random network requires either p or m")
    return G

# Real Network
def _create_real_network(file_path):
    try:
        with open(file_path, 'r') as f:
            f.readline()#Skip the header row "Source,Target"
            content = f.read()
        
        string_io = StringIO(content)
        G = nx.read_edgelist(
            string_io, 
            nodetype=int, 
            delimiter=',', 
            data=False, 
            create_using=nx.Graph()
        )
        return G
    
    except FileNotFoundError:
        raise FileNotFoundError(f"Real network file not found: {file_path}")
    except Exception as e:
        raise RuntimeError(f"Create real network failed: {str(e)}")

def create_network(network_type, **kwargs):
    '''
    Unified Create Interface
    
    Parameters:
    network_type: Network type ('regular', 'small_world', 'scale_free', 'real')
    **kwargs:
        - regular: n (number of nodes), k (number of neighbors per node)
        - small_world: n (number of nodes), k (number of neighbors per node), p_network (rewiring probability)
        - scale_free: n (number of nodes), m (number of edges when adding a new node)
        - random: n (number of nodes), p (probability of edge creation) or m (number of edges)
        - real: file_path (file path of real network data)
        - All network types: seed (random seed for reproducibility)    

    Returns:
    NetworkX graph object
    '''
    # Get random seed from kwargs if provided
    seed = kwargs.get('seed', None)
    
    if network_type == 'regular':
        G = _create_regular_network(kwargs['n'], kwargs['k'], seed=seed)
    elif network_type == 'small_world':
        G = _create_small_world_network(kwargs['n'], kwargs['k'], kwargs['p_network'], seed=seed)
    elif network_type == 'scale_free':
        G = _create_scale_free_network(kwargs['n'], kwargs['m'], seed=seed)
    elif network_type == 'random':
        G = _create_random_network(kwargs['n'], kwargs.get('p', 0), kwargs.get('m', 0), seed=seed)
    elif network_type == 'real':
        G = _create_real_network(kwargs['file_path'])
    else:
        raise ValueError("Unsupported network type: %s" % network_type)

    return G
