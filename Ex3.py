import scipy
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import os
import cvxpy as cp
from pathlib import Path

base_path = Path(__file__).parent
os.makedirs(base_path / "plots/Ex3", exist_ok=True)
f = scipy.io.loadmat(base_path / "mat_files/flow.mat")["flow"].reshape(
    28,
)
C = (
    scipy.io.loadmat(base_path / "mat_files/capacities.mat")["capacities"]
    .reshape(
        28,
    )
    .astype(np.float64)
)
B = scipy.io.loadmat(base_path / "mat_files/traffic.mat")["traffic"]
l = (
    scipy.io.loadmat(base_path / "mat_files/traveltime.mat")["traveltime"]
    .reshape(28)
    .astype(np.float64)
)

# Set the number of nodes and edges
n_nodes, n_edges = B.shape

# Initialize the graph
DG = nx.DiGraph()

# Set list of nodes
nodes = [i+1 for i in range(n_nodes)]

# Initialize list of edges
edges = []

# Constuct the Graph
for i, col in enumerate(B.T):
    tail = np.argwhere(col == 1)[0, 0] + 1
    head = np.argwhere(col == -1)[0, 0] + 1
    edges.append((tail, head))
    DG.add_edge(tail, head, capacity=C[i], weight=l[i])

# set positions for visualization
pos = {
    1: [-0.2, 0],
    2: [1, 0],
    3: [2, 0],
    4: [4, 0],
    5: [5.5, -0.5],
    6: [0.2, -1],
    7: [1, -1],
    8: [2, -1],
    9: [3, -1],
    10: [1, -3],
    11: [2, -3],
    12: [3, -3],
    13: [4.5, -3.5],
    14: [5.5, -3.5],
    15: [2, -4.5],
    16: [3, -4.5],
    17: [5.5, -4.5],
}

# Plot the graph
plt.figure(figsize=(8, 5))
edge_labels = nx.get_edge_attributes(DG, "capacity")
nx.draw(DG, with_labels=True, pos=pos, node_color="white", edgecolors="black")
nx.draw_networkx_edge_labels(DG, pos, edge_labels, font_size=6)


# Save the image
plt.savefig(base_path / "plots/Ex3/graph.png", dpi=300)
plt.show()
plt.close()


# -------------------------------------------
# ------- Exercise 3.a: Shortest Path -------
# -------------------------------------------

# Set the origin and the destination (1, 17)
origin = 1        
destination = 17

# Define the exogenous flow vector nu
tau = 1
nu = np.zeros(n_nodes)
nu[origin - 1] = 1
nu[destination - 1] = -1
nu = tau * nu

# Initialize the variables
sp = cp.Variable(n_edges)

# Define the objective (total length)
obj = cp.Minimize(l.T @ sp)

# Define the constraints (positive flow, bounded flow, mass conservation)
constraints = [sp >= 0, sp <= C, B @ sp == nu]

# Construct the Problem
prob = cp.Problem(obj, constraints)

# The optimal objective value is returned by `prob.solve()`.
result = prob.solve()

print("Minimum path total time:", result)

# -------------------------------------------------
# -------- Visualization: Shortest Path -----------
# -------------------------------------------------

# define the function to plot the path
def plot_path_from_flow(G, edges, sp, pos=None, tol=1e-6, title="Selected path from flow"):

    # convert flow vector into dict
    sp_dict = {e: float(val) for e, val in zip(edges, sp)}

    # select flows from the solution
    path_edges = [e for e, val in sp_dict.items() if abs(val) > tol]

    # define an auxiliary graph to find the path
    G_path = nx.DiGraph()
    G_path.add_edges_from(path_edges)

    # Find start node (in-degree 0)
    start_nodes = [n for n in G_path.nodes() if G_path.in_degree(n) == 0]
    start = start_nodes[0]

    # reconstruct by walking forward
    ordered_nodes = [start]
    current = start
    while True:
        succ = list(G_path.successors(current))
        if not succ:
            break
        current = succ[0]
        ordered_nodes.append(current)

    # Create string representation
    path_string = " → ".join(str(n) for n in ordered_nodes)

    plt.figure(figsize=(7, 5))

    # background graph
    nx.draw(
        G, pos,
        with_labels=True,
        node_color="white",
        edgecolors="black",
        node_size=300,
        width=0.5,
        edge_color="lightgray",
        arrows=G.is_directed(),
        arrowsize=15,
    )

    # color the pah
    if path_edges:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=path_edges,
            width=3.0,
            edge_color="tab:red",
            arrows=G.is_directed(),
            arrowsize=20,
        )

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()

    return path_string

# Plot the shortest path
path_string = plot_path_from_flow(DG, edges, sp.value, pos=pos, title="Shortest path")

# Save the image
plt.savefig(base_path / "plots/Ex3/shortest_path.png", dpi=300)
plt.show()
plt.close()

# Print the shortest Path
print("Shortest path from node 1 to node 17: ", path_string)

# --------------------------------------------
# -------- Exercise 3.b: Maximum Flow --------
# --------------------------------------------

max_flow, dict_edges = nx.maximum_flow(DG, 1, 17)
print("Maximum flow: ", max_flow)

"""
ALTERNATIVE ITERATIVE SOLUTION USING THE OPTIMIZER

# set the origin and the destination (1, 17)
origin = 0          
destination = 16

# define nu
nu = np.zeros(n_nodes)
nu[origin - 1] = 1
nu[destination - 1] = -1

# initialize the flow variables
f = cp.Variable(n_edges)

# initialize the throughput variables
tau = cp.Variable(1)

# define the objective (maximum throughput)
obj = cp.Maximize(tau)

# define the constraints (positive flow, bounded flow, mass conservation)
constraints = [f >= 0, f <= C, B @ f == tau * nu]

# define the problem through objective and constraints
prob = cp.Problem(obj, constraints)

# solve the optimization problem
result = prob.solve()

# print the maximum flow
print("Maximum flow: ", result)
"""

# ------------------------------------------------
# ------- Exercise 3.c: Exogenous Net Flow -------
# ------------------------------------------------

# initialize the inflow/outflow dictionary {node : [inflow, outflow]}
flowDict = {i+1 : [0,0] for i in range(n_nodes)}

for flow, (tail, head) in zip(f, edges):
    flowDict[int(head)][0] += int(flow) # update the outflow of the tail
    flowDict[int(tail)][1] += int(flow) # update the inflow of the head

# it is possible to compute the exogenous flow vector
nu = [int(outflow - inflow)for inflow, outflow in flowDict.values()]

# print the exogenous flow vector
print("The exogenous net flow (satisfying Bf = v) is:", list(zip(nodes, nu)))
print("Sum of the exogeneous net flow =", np.sum(nu))


# ---------------------------------------------
# ------- Exercise 3.d: Social optimum  -------
# ---------------------------------------------

# Create nu_single_node for the social optimum problem
nu_single_node = np.zeros_like(nu)
nu_single_node[0] = nu[0]
nu_single_node[-1] = -nu[0]

# Check the feasibility of the problem
print("Is the flow optimization problem feasible?", nu[0] < max_flow)

# Initialize the variables
f_social_optimum = cp.Variable(n_edges)

# Define the objective
objective_function = cp.multiply(l * C, cp.inv_pos(1 - f_social_optimum / C)) - l * C
objective = cp.Minimize(cp.sum(objective_function))

# Define the constraints (positive flow, bounded flow, mass conservation)
constraints = [
    B @ f_social_optimum == nu_single_node,
    f_social_optimum >= 0,
    f_social_optimum <= C,
]

# Construct the problem
prob = cp.Problem(objective, constraints)

# The optimal objective value is returned by `prob.solve()`.
social_optimum_cost = prob.solve()
social_optimum_flows = f_social_optimum.value

# The optimal value for f is stored in `f.value`.
print("Optimal flows (social optimum):", social_optimum_flows)
print("Optimal cost (social optimum):", social_optimum_cost)


# -------------------------------------------------
# ------- Exercise 3.e: Wardrop equilibrium -------
# -------------------------------------------------

# Initialize the variables
f_wardrop = cp.Variable(n_edges)

# Define the objective for the Wardrop equilibrium (computing the integral)
objective_function_wardrop = cp.multiply(
    -l * C, cp.log(1 - f_wardrop / C)  # arg of log is greater than 0 since f < C
)
objective_wardrop = cp.Minimize(cp.sum(objective_function_wardrop))

# Define the constraints (positive flow, bounded flow, mass conservation)
constraints_wardrop = [B @ f_wardrop == nu_single_node, f_wardrop >= 0, f_wardrop <= C]

# Construct the problem
prob_wardrop = cp.Problem(objective_wardrop, constraints_wardrop)

# The optimal objective value is returned by `prob.solve()`.
cost_wardrop = prob_wardrop.solve()
wardrop_flows = f_wardrop.value

# The optimal value for f is stored in `f.value`.
print("Optimal flows (Wardrop equilibrium):", wardrop_flows)

# Define the function to plug the flow back into the SO-TAP
def cost(flows):
    return np.sum(l * flows / (1 - flows / C))

# Print the social cost at the Wardrop equilibrium
print("Cost at Wardrop equilibrium:", cost(wardrop_flows))

# Compute and print the Price of Anarchy
poa = cost(wardrop_flows) / social_optimum_cost
print("Price of Anarchy:", poa)

# -------------------------------------------------
# --- Visualization: Social Optimum vs Wardrop ----
# -------------------------------------------------

# Define the function to plot Social Optimum vs Wardrop flows
def plot_so_vs_ward(G, pos, f_so, f_ward, title):

    maxflow = max(f_so.max(), f_ward.max(), 1e-9)

    # scale widths
    w_so    = 0.5 + 5.5 * (f_so / maxflow)
    w_ward  = 0.5 + 5.5 * (f_ward / maxflow)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    edge_ward_labels = {}
    edge_so_labels = {}

    for i, edge in enumerate(G.edges):
        edge_ward_labels[edge] = str(round(f_ward[i], 2))
        edge_so_labels[edge] = str(round(f_so[i], 2))

    # --- SYSTEM OPTIMUM ---
    nx.draw(
        G, pos=pos, ax=ax[0],
        with_labels=True,
        node_color="white",
        edgecolors="black",
        node_size=300,
        width=w_so
    )

    nx.draw_networkx_edge_labels(G, pos, ax= ax[0], edge_labels=edge_so_labels, font_size=6)
    ax[0].set_title("System Optimum", fontsize=10)
    ax[0].axis("off")

    # --- WARDROP EQUILIBRIUM ---
    nx.draw(
        G, pos=pos, ax=ax[1],
        with_labels=True,
        node_color="white",
        edgecolors="black",
        node_size=300,
        width=w_ward
    )
    nx.draw_networkx_edge_labels(G, pos, ax= ax[1], edge_labels=edge_ward_labels, font_size=6)
    ax[1].set_title("Wardrop Equilibrium", fontsize=10)
    ax[1].axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig

# Plot the comparison
fig = plot_so_vs_ward(DG, pos, f_social_optimum.value, f_wardrop.value, title = "System Optimum vs Wardrop Equilibrium")

# Save the image
plt.savefig(base_path / "plots/Ex3/SOvsWAR.png", dpi=300)
plt.show()
plt.close()


# -----------------------------------------------
# ------------- Exercise 3.f: Tolls -------------
# -----------------------------------------------

# Define the tolls according to the formula f* tau'(f*)
tolls = social_optimum_flows * l / (C * (1 - social_optimum_flows / C) ** 2)


# Initialize the variables
f_wardrop = cp.Variable(n_edges)

# Define the objective for the Wardrop equilibrium (computing the integral)
objective_function_wardrop = cp.multiply(
    -l * C, cp.log(1 - f_wardrop / C)       # arg of log is greater than 0 since f < C
) + cp.multiply(tolls, f_wardrop)           # add tolls.T @ f
objective_wardrop = cp.Minimize(cp.sum(objective_function_wardrop))

# Define the constraints (positive flow, bounded flow, mass conservation)
constraints_wardrop = [B @ f_wardrop == nu_single_node, f_wardrop >= 0, f_wardrop <= C]

# Construct the problem
prob_wardrop = cp.Problem(objective_wardrop, constraints_wardrop)

# The optimal objective value is returned by `prob.solve()`.
cost_wardrop = prob_wardrop.solve()

# The optimal value for f is stored in `f.value`.
wardrop_flows = f_wardrop.value
print("Optimal flows (Wardrop equilibrium):", wardrop_flows)

# Print the social cost at the Wardrop equilibrium with tolls
print("Cost at Wardrop equilibrium with tolls:", cost(wardrop_flows))


# Print the new Price of Anarchy with tolls
print(
    "New Price of Anarchy with tolls:",
    cost(wardrop_flows) / social_optimum_cost,
)

# ---------------------------------------------------------------
# --- Exercise 3.g: New costs (using difference to free flow) ---
# ---------------------------------------------------------------

# SOCIAL OPTIMUM

# Initialize the Variables
f_social_optimum = cp.Variable(n_edges)

# Define the Objective
objective_function = (
    cp.multiply(l * C, cp.inv_pos(1 - f_social_optimum / C))
    - l * C
    - cp.multiply(l, f_social_optimum)
)
objective = cp.Minimize(cp.sum(objective_function))

# Define the constraints (positive flow, bounded flow, mass conservation)
constraints = [
    B @ f_social_optimum == nu_single_node,
    f_social_optimum >= 0,
    f_social_optimum <= C,
]

# Construct the problem
prob = cp.Problem(objective, constraints)

# The optimal objective value is returned by `prob.solve()`.
social_optimum_cost = prob.solve()

# The optimal value for f is stored in `f.value`.
social_optimum_flows = f_social_optimum.value
print("Optimal flows (social optimum with new costs):", social_optimum_flows)

# Print the social cost
print("Optimal cost (social optimum with new costs):", social_optimum_cost)

# WARDROP EQUILIBRIUM

# Initialize the variables
f_wardrop = cp.Variable(n_edges)

# Define the objective for the Wardrop equilibrium (computing the integral)
objective_function_wardrop = cp.multiply(
    -l * C, cp.log(1 - f_wardrop / C)
) - cp.multiply(l, f_wardrop)
objective_wardrop = cp.Minimize(cp.sum(objective_function_wardrop))

# Define the constraints (positive flow, bounded flow, mass conservation)
constraints_wardrop = [B @ f_wardrop == nu_single_node, f_wardrop >= 0, f_wardrop <= C]

# Construct the Problem
prob_wardrop = cp.Problem(objective_wardrop, constraints_wardrop)

# The optimal objective value is returned by `prob.solve()`.
cost_wardrop = prob_wardrop.solve()

# The optimal value for f is stored in `f.value`.
wardrop_flows = f_wardrop.value
print("Optimal flows (Wardrop equilibrium with new costs):", wardrop_flows)

# Define the function to plug the flow back into the SO-TAP
def new_cost(flows):
    return np.sum(l * flows / (1 - flows / C) - l * flows)

# Print the social cost at the Wardrop equilibrium
print("Cost at Wardrop equilibrium with new costs:", new_cost(wardrop_flows))

# Define the tolls according to the formula f* tau'(f*)
tolls = social_optimum_flows * l / (C * (1 - social_optimum_flows / C) ** 2)

# Initilize the variables
f_wardrop = cp.Variable(n_edges)

# Define the objective for the Wardrop equilibrium (computing the integral)
objective_function_wardrop = (
    cp.multiply(-l * C, cp.log(1 - f_wardrop / C))      # arg of log is greater than 0 since f < C     
    - cp.multiply(l, f_wardrop)
    + cp.multiply(tolls, f_wardrop)                     # add tolls.T @ f
)
objective_wardrop = cp.Minimize(cp.sum(objective_function_wardrop))

# Define the constraints (positive flow, bounded flow, mass conservation)
constraints_wardrop = [B @ f_wardrop == nu_single_node, f_wardrop >= 0, f_wardrop <= C]

# Construct the Problem
prob_wardrop = cp.Problem(objective_wardrop, constraints_wardrop)

# The optimal objective value is returned by `prob.solve()`.
cost_wardrop = prob_wardrop.solve()
wardrop_flows = f_wardrop.value

# The optimal value for f is stored in `f.value`.
print("Optimal flows (Wardrop equilibrium with new costs and tolls):", wardrop_flows)

# Print the social cost
print("Cost at Wardrop equilibrium with new costs and tolls:", new_cost(wardrop_flows))

# Plot the comparison
fig = plot_so_vs_ward(DG, pos, f_social_optimum.value, f_wardrop.value, title = "System Optimum vs Wardrop Equilibrium (Free-Flow-Based Costs)")

# Save the image
plt.savefig(base_path / "plots/Ex3/NEW_SOvsWAR.png", dpi=300)
plt.show()
plt.close()