# Network Dynamics and Learning - Homeworks
Repository for working on the homeworks of the course Network Dynamics and Learning.


The homework consists of three main exercises:

Exercise 1 — Maximum Flow and Network Capacity

We analyze the directed network shown in Figure 1:

**Exercise1:**

Compute capacities of all cuts and find the minimum cut.

Distribute an extra integer capacity x ≥ 0 to maximize throughput from o to d.
→ Plot throughput as a function of x.

Add an optional new link e8 with capacity 1 and repeat the optimization.

Files:
[Exercise1](Homework_1/Ex1.py)

Exercise 2 — Centrality Measures on Graph G

We work with the graph in Figure 2 to compute and analyze node centralities.

**Exercise2:**

Compute Katz centrality with β = 0.15.

Write a distributed PageRank algorithm.

Compare the centralities of nodes n6 and n9.

Compute PageRank for β ∈ {0, 1/4, 1/2, 3/4, 1} and analyze monotonicity.

Files:

[Exercise2](Homework_1/Ex2.py)

**Exercise3:**
— Traffic Assignment on the Los Angeles Highway Network

Using the provided .mat files, we study routing and equilibrium on a simplified LA network.
tasks:
Compute the shortest (fastest) path from node 1 → 17.

Compute maximum flow between nodes 1 and 17.

Compute the exogenous inflow vector ν.

Find the system optimum f* using convex optimization (CVXPY).

Compute Wardrop equilibrium f(0).

Introduce tolls and compute the new equilibrium f(ω).

Compute an alternative system optimum based on excess travel time and construct tolls that enforce it.

Files:

[Exercise3](Homework_1/Ex3.py)
Dataset files in [matfile](Homework_1/mat_files)


**How to Run the Code**

Exercise 1:
```
python Ex1.py
```
Exercise 2:
```
python Ex2.py
```
Exercise 3:
```
python Ex3.py
```

**Dependencies required:**
* networkx
* cvxpy
* numpy
* matplotlib

**Report:**

The final PDF report is located at: [report](Scarpino_Report_HW1.pdf)

It contains:

* Explanation of methods
* All plotted results
* Answers to theoretical questions

**Collaboration**:
S346205 Luciano Scarpino, S334015 Andrea Vasco Grieco, S329057 shadi mahboubpardahi, S346378 Salvatore Nocita