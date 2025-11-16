import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

plot_dir = Path(__file__).parent / "plots" / "Ex2"
os.makedirs(plot_dir, exist_ok=True)

# --------------------------------------------------------------
# ------ Creation and visualization of the graph ---------------
# --------------------------------------------------------------

nodes = []
for i in range(15):
  nodes.append(f'n{i+1}')

edges = {('n1','n2'),('n1','n3'),('n1','n4'),('n1','n5'),('n1','n6'),
         ('n2','n1'),('n2','n3'),('n2','n4'),('n2','n5'),('n2','n6'),
         ('n3','n1'),('n3','n2'),('n3','n4'),('n3','n5'),('n3','n6'),
         ('n4','n1'),('n4','n2'),('n4','n3'),('n4','n5'),('n4','n6'),
         ('n5','n1'),('n5','n2'),('n5','n3'),('n5','n4'),('n5','n6'),
         ('n6','n1'),('n6','n2'),('n6','n3'),('n6','n4'),('n6','n5'),
          ('n6','n7'),('n6','n15'),('n7','n8'),('n8','n9'),('n9','n10'),
         ('n9','n14'),('n9','n13'),('n9','n12'),('n9','n11'),('n9','n10')
         }

pos = {
    "n1" : (5,-1.5),
    "n2" : (9,-1.5),
    "n3" : (11,0),
    "n4" : (9,1.5),
    "n5" : (5,1.5),
    "n6" : (3,0),
    "n7" : (1,0),
    "n8" : (-1,0),
    "n9" : (-3,0),
    "n10" : (-3,1.5),
    "n11" : (-4.6,1),
    "n12" : (-5,0),
    "n13" : (-4.6,-1),
    "n14" : (-3,-1.5),
    "n15" : (1,1.5)
}

G = nx.Graph()
G.add_nodes_from(nodes)
G.add_edges_from(edges)

fig1, ax1 = plt.subplots(figsize=(14,6))
nx.draw(G, pos, with_labels=True, node_size=800, ax=ax1)

plt.savefig(plot_dir / "graph_ex2.png",bbox_inches="tight")
plt.show()
plt.close(fig1)

# --------------------------------------------------------------
# ------ Computation of Katz centrality ------------------------
# --------------------------------------------------------------

def compute_katz_centrality(G,W,beta,tol,max_iter=10000):
    N = G.number_of_nodes()
    mu = np.ones((N,1))/N   # Uniform distribution

    w,u = np.linalg.eig(W)
    w = w.real
    z0 = np.ones((N,1))/N  # Random Start
    z_old = z0

    for _ in range(max_iter):
        z_new = (1-beta)/max(w) * W.T @ z_old + beta * mu   # Iterative equation
        if np.linalg.norm(z_new-z_old) < tol:
            break
        else:
            z_old = z_new

        z_distr = z_new

        z_norm = z_distr/sum(z_distr)  # Normalize

    return(dict(zip(G.nodes,z_norm.flatten())))

W = nx.adjacency_matrix(G).toarray()
katz_centrality = compute_katz_centrality(G,W,beta=0.15,tol=1e-5,max_iter=10000)

fig2, ax2 = plt.subplots(figsize=(14,6))
nx.draw(G,pos,
         with_labels=True,
         nodelist=katz_centrality.keys(),
         node_size = [d*11550 for d in katz_centrality.values()],
         node_color=list(katz_centrality.values()),
         cmap=plt.cm.Reds,
         font_size=6,
         font_color='black',
         edgecolors='black',
         linewidths=1.0)

sm = plt.cm.ScalarMappable(
        cmap=plt.cm.Reds,
        norm=plt.Normalize(
            vmin=min(katz_centrality.values()),
            vmax=max(katz_centrality.values())
        )
    )
sm.set_array([])

plt.colorbar(sm, ax=ax2, label="PageRank centrality")
plt.savefig(plot_dir / "katz_centrality_graph.png", bbox_inches="tight")
plt.show()
plt.close(fig2)

# --------------------------------------------------------------
# ----- Computation of PageRank (Distributed) centrality -------
# --------------------------------------------------------------

def compute_pageRank_centrality(G,degrees,beta=0.15,tol=13-5,max_iter=1000):
  nodes = G.nodes
  N = G.number_of_nodes()
  idx = {v:i for i,v in enumerate(nodes)}   # Map nodes with indices

  z0 = np.ones((N,1))/N
  mu = np.ones((N,1))/N
  z_old = z0

  for _ in range(max_iter):
    z_new = np.zeros((N,1))
    for idx_i,i in enumerate(nodes):
      s = 0.0
      neighbors_of_i = list(nx.neighbors(G,i))
      for j in neighbors_of_i:
        idx_j = idx[j]
        if degrees[idx_j] > 0:
          s += z_old[idx_j,0]/degrees[idx_j]
        z_new[idx_i,0] = beta * mu[idx_i,0] + (1-beta) * s

    dm = z_old[degrees == 0].sum()          # Handle nodes without outgoing edges
    if dm > 0:
      z_new += (1 - beta) * dm / N    # Re-distribute probability "stuck" in these nodes

    if np.linalg.norm(z_new - z_old) < tol:
      break
    z_old = z_new

  z_norm = z_new/sum(z_new)

  return dict(zip(G.nodes,z_norm.flatten()))

degrees = np.sum(W,axis=1)
pagerank_centrality = compute_pageRank_centrality(G,degrees=degrees,beta=0.15,tol=1e-5,max_iter=1000)

fig3, ax3 = plt.subplots(figsize=(14,6))
nx.draw(G,pos,
         with_labels=True,
         nodelist=pagerank_centrality.keys(),
         node_size = [d*11550 for d in pagerank_centrality.values()],
         node_color=list(pagerank_centrality.values()),
         cmap=plt.cm.Reds,
         font_size=6,
         font_color='black',
         edgecolors='black',
         linewidths=1.0)

sm = plt.cm.ScalarMappable(
        cmap=plt.cm.Reds,
        norm=plt.Normalize(
            vmin=min(pagerank_centrality.values()),
            vmax=max(pagerank_centrality.values())
        )
    )
sm.set_array([])

plt.colorbar(sm, ax=ax3, label="PageRank centrality")
plt.savefig(plot_dir / "PageRank_centrality_graph.png")
plt.show()
plt.close(fig3)

# --------------------------------------------------------------
# --------- PageRank with different beta values ----------------
# --------------------------------------------------------------

beta_testers = [0,0.25,0.5,0.75,1]
centralities = {}

for b in beta_testers:
  centrality = compute_pageRank_centrality(G,degrees=degrees,beta=b,tol=1e-5,max_iter=10000)
  centralities[b] = centrality

fig4, ax4 = plt.subplots(figsize=(10,4))

for i in beta_testers:
  centrality = centralities[i]
  values = centrality.values()

  ax4.plot(list(values), label='beta {0:.2f}'.format(i))

ax4.set_xlabel('Node index')
ax4.set_ylabel('PageRank centrality value')
ax4.set_title('PageRank Centrality vs Node Index for different beta')
ax4.legend()
plt.savefig(plot_dir / "PageRank Centrality vs Node Index for different beta.png")
plt.show()
plt.close(fig4)

# --------------------------------------------------------------
# ------------ PageRank speed of convergence -------------------
# --------------------------------------------------------------

max_iters = [10,25,50]
iter_centralities = {}

for it in max_iters:
   centrality = compute_pageRank_centrality(G,degrees=degrees,beta=0.15,tol=1e-5,max_iter=it)
   iter_centralities[it] = centrality

benchmark = compute_pageRank_centrality(G,degrees=degrees)                            # Benchmark has no iteraztion limit (10000)
benchmark_values = np.array(list(benchmark.values()))
errors = [np.linalg.norm(np.array(list(iter_centralities[it].values()))-benchmark_values) for it in max_iters]

plt.figure(figsize=(8,4))
plt.plot(max_iters, errors, marker='o')
plt.xlabel("Number of Iterations")
plt.ylabel("Norm-2 error")
plt.title("Convergence of PageRank")
plt.grid(True)
plt.savefig(plot_dir / "Convergence of PageRank.png")
plt.show()

for i in range(len(errors)):
  print("-" * 50)
  print(f'Error with {max_iters[i]} iterations: {errors[i]}')
  print("-" * 50)