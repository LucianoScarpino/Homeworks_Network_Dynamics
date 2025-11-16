import os
from pathlib import Path

from itertools import combinations
import matplotlib.pyplot as plt
import networkx as nx

# Utilites
dashed_line = "-" * 80  # A dashed line for better console output readability
plot_dir = Path(__file__).parent / "plots" / "Ex1"  # Base directory for saving figures
os.makedirs(plot_dir, exist_ok=True)  # Create the directory if it doesn't exist

# --------------------------------------------------------------
# ------ Creation and visualization of the directed graph ------
# --------------------------------------------------------------
DG = nx.DiGraph()  # Create a directed graph

# Create edges along with their capacities
edges = {
    ("o", "a", 3),
    ("o", "b", 3),
    ("a", "b", 1),
    ("b", "c", 3),
    ("a", "d", 3),
    ("c", "d", 2),
}
# Prepare edges with capacity attribute
edges_with_capacities = [(start, end, {"capacity": c}) for start, end, c in edges]
DG.add_edges_from(edges_with_capacities)  # Add edges to the directed graph

DG_backup = (
    DG.copy()
)  # Backup of the original graph (used to reset modifications later)


# ****** Visualization of the directed graph ******
plt.figure(figsize=(8, 6))
# Define positions for each node for better visualization
pos = {
    "o": (0, 0),
    "a": (1, 1),
    "b": (1, 0),
    "c": (1, -1),
    "d": (2, 0),
}

# Draw the graph
nx.draw(DG, pos, with_labels=True, arrows=True, node_size=800)

# Label edges with their capacities
edge_labels = {(u, v): w for u, v, w in DG.edges.data("capacity")}
nx.draw_networkx_edge_labels(
    DG, pos, edge_labels=edge_labels, font_size=11, rotate=False
)

plt.axis("off")
plt.savefig(plot_dir / "graph_ex1.png")
plt.clf()


# ----------------------------------------------------
# ------- 1. Computation of all cut capacities -------
# ----------------------------------------------------

print(dashed_line)
print("1.1 Computation of all cut capacities\n")

# List of nodes excluding source 'o' and sink 'd'
nodes = [node for node in DG.nodes if node not in ["o", "d"]]


def powerset(iterable):
    """Returns the powerset of the given iterable."""
    s = list(iterable)
    final_list = []
    for r in range(len(s) + 1):
        final_list.extend(list(combinations(s, r)))
    return final_list


cut_capacities = []

# Iterate over all subsets of nodes to compute cut capacities
# For each subset S, we consider the cut (S U {o}, V \ S U {d})
for subset in powerset(nodes):
    # Initialize data to compute current cut
    cut_capacity = 0
    current_subset = ["o"] + list(subset)  # Include source 'o'
    complementary_subset = list(set(nodes) - set(current_subset)) + [
        "d"
    ]  # Include sink 'd'
    edges_in_cut = []

    # Compute the cut capacity for the current subset as
    # the sum of capacities of edges going from current_subset
    # to the complementary_subset
    for element in current_subset:
        for complementary_element in complementary_subset:
            if DG.has_edge(element, complementary_element):
                cut_capacity += DG[element][complementary_element]["capacity"]
                edges_in_cut.append(f"{element}{complementary_element}")
    cut_capacities.append(cut_capacity)

    # Print the details of the current cut
    print("Current subset:", current_subset)
    print("Complementary subset:", complementary_subset)
    print("Edges in cut:", edges_in_cut)
    print("Cut capacity:", cut_capacity, end="\n\n")

# Output the minimum cut capacity
print("The minimum cut capacity is:", min(cut_capacities))


# ---------------------------------------------------------
# ----------- 2. Maximum throughput computation -----------
# ---------------------------------------------------------

print(dashed_line)
print("1.2 Maximum throughput computation over 50 iterations increasing capacity\n")

DG = DG_backup.copy()  # Restore the original graph for modifications
max_flows = [nx.minimum_cut(DG, "o", "d")[0]]  # Initial max flow value
for x in range(50):
    if x == 0:
        DG["c"]["d"]["capacity"] += 1
    elif x % 2:
        DG["o"]["a"]["capacity"] += 1
    else:
        DG["a"]["d"]["capacity"] += 1
    min_cut_value, _ = nx.minimum_cut(DG, "o", "d")
    max_flows.append(min_cut_value)  # By max-flow min-cut theorem

plt.figure(figsize=(8, 6))
plt.plot(range(len(max_flows)), max_flows, linewidth=3)
plt.title("Maximum throughput vs Iterations", fontsize=18)
plt.ylim(bottom=0)
plt.xlabel("Additional capacity (x)", fontsize=16)
plt.ylabel("Maximum throughput", fontsize=16)
plt.grid()
plt.savefig(plot_dir / "max_throughput_ex1.png")
plt.clf()


# Output the final maximum throughput value
print("The final maximum throughput value (after 50 iterations) is:", max_flows[-1])


# ------------------------------------------------------
# -------- 3. Maximum throughput adding one edge -------
# ------------------------------------------------------

print(dashed_line)
print(
    "1.3 Maximum throughput computation over 50 iterations adding edge (o,d)"
    "\n    increasing capacity\n"
)
DG = DG_backup.copy()  # Restore the original graph for modifications

DG.add_edge("o", "d", capacity=1)  # Add the new edge with capacity 1

max_flows_with_new_edge = [
    nx.minimum_cut(DG, "o", "d")[0]
]  # Initial max flow value with new edge

print("Initial maximum throughput (with new edge):", max_flows_with_new_edge[0])


for x in range(50):
    DG["o"]["d"]["capacity"] += 1
    min_cut_value, _ = nx.minimum_cut(DG, "o", "d")
    max_flows_with_new_edge.append(min_cut_value)  # By max-flow min-cut theorem

plt.figure(figsize=(8, 6))
plt.plot(range(len(max_flows_with_new_edge)), max_flows_with_new_edge, linewidth=3)
plt.title("Maximum throughput vs Iterations (with new edge)", fontsize=18)
plt.xlabel("Additional capacity (x)", fontsize=16)
plt.ylabel("Maximum throughput", fontsize=16)
plt.grid()
plt.savefig(plot_dir / "max_throughput_ex1_new_edge.png")
plt.clf()

# Output the final maximum throughput value with the new edge
print(
    "The final maximum throughput value (after 50 iterations) with the new edge is:",
    max_flows_with_new_edge[-1],
)

print(dashed_line)
