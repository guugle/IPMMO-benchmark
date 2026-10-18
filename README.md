# IPMMO: Unifying Benchmarks and Models for Propagation Optimization

## Project Overview
The problem of optimizing information propagation has always been a complex optimization issue. Its difficulty stems from the diversity of problems, propagation models, and scenarios, as well as the lack of comparable standards. This paper integrates existing models and network scenarios to construct an exploratory benchmark named IPMMO.It consists of 4 typical optimization problems, named Information Maximization, Information Blocking Maximization, Propagation Maximization, and Propagation Minimization. Regular, random, scale-free,and small-world networks are introduced in the benchmark as network
testing environments. This research promotes the standardization of optimization objectives in this field to some extent. 

## Paper

**IPMMO: An Exploratory Benchmark for Information Propagation Optimization** was published in the proceedings of the International Computer Science Conference (2025), pages 224–236, by Springer Nature Singapore.

[Read the paper (PDF)](docs/papers/IPMMO_2025.pdf)

## Citation

If you use IPMMO in your research, please cite:

> Gu G, Zuo W, Zhao T F, et al. IPMMO: An Exploratory Benchmark for Information Propagation Optimization[C]//International Computer Science Conference. Singapore: Springer Nature Singapore, 2025: 224-236.

## Project Structure
```
IPMMO-benchmark/
├── README.md                # Project documentation
├── requirements.txt         # Dependencies list
├── data/                    # Data directory
│   └── csv/                 # Network data in CSV format
├── docs/                    # Documentation and publications
│   └── papers/
│       └── IPMMO_2025.pdf   # Published IPMMO paper
├── src/                     # Source code directory
│   ├── models/              # Propagation model implementations
│   ├── nets/                # Network generation and processing tools
│   └── problems/            # Problem definitions and solving methods
└── tests/                   # Test and experiment scripts
    └── output/              # Experiment results output directory
```

## Installation Guide
- Python 3.11.9
- Install dependencies: `pip install -r requirements.txt`

## Supported Network Topologies

| Network Type | Number of Nodes | Parameters | Description |
|-------------|----------------|------------|-------------|
| Regular Graph (RG) | 100 | k=2 | Regular network where each node connects to k nearest neighbors |
| Watts-Strogatz (WS) | 100 | p=0.2, 0.5, 0.8 | Small-world network with p as rewiring probability |
| Barabási-Albert (BA) | 100 | k=2 | Scale-free network with preferential attachment mechanism |
| Erdős-Rényi (ER) | 100 | p=0.2 | Random graph with edge connection probability p |

## Problem Definitions

### 1. Influence Maximization (IM)
Select k seed nodes to maximize the number of nodes ultimately influenced during the information propagation process.

### 2. Influence Blocking Maximization (IBM)
In a competitive environment, select k blocking nodes to maximize the blocking effect on the target influence propagation.

### 3. Propagation Maximization (PMax)
Maximize the overall propagation effect by optimizing network characteristics or propagation parameters.

### 4. Propagation Minimization (PMin)
Minimize the spread of harmful information or diseases through optimization strategies.

## Propagation Models

### 1. Information Propagation Models
- **IC Model**: Independent Cascade Model. Once activated, a node independently attempts to activate its neighbors with a certain probability.
- **LT Model**: Linear Threshold Model. A node is activated when the cumulative influence it receives exceeds a threshold.

### 2. Epidemic Models
- **SEIR Model**: Susceptible-Exposed-Infected-Recovered Model. Adds a latent period stage.

## How to Run Tests

```bash
# Run Influence Maximization test
python tests/IM_test.py

# Run Influence Blocking Maximization test
python tests/IBM_test.py

# Run Propagation Maximization test
python tests/PMax_test.py

# Run Propagation Minimization test
python tests/PMin_test.py
```

Test results will be saved in the `tests/output/` directory.

## Evaluation Metrics

### Information Propagation Problems
- Propagation Scope: Number of nodes ultimately activated
- Propagation Speed: Number of steps required to reach a stable state
- Algorithm Efficiency: Computational time and resource consumption

## Experiment Results
After running tests, the framework generates various visualization charts in SVG format, including algorithm comparisons, network topology performance comparisons, and propagation model effect comparisons. All results are saved in the `tests/output/` directory.
