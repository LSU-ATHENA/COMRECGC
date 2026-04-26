import torch
import matplotlib.pyplot as plt
import networkx as nx
from graph_draw import smiles_to_graph, pyg_to_nx

data = torch.load("data/mutagenicity/processed/data_609.pt")
print(type(data))
G = pyg_to_nx(data)

print(G)

plt.figure(figsize=(8, 8))

pos = nx.kamada_kawai_layout(G)

nx.draw_networkx_nodes(G, pos, node_size=300)
nx.draw_networkx_edges(G, pos, width=1)

labels = {n: G.nodes[n]['label'] for n in G.nodes}
nx.draw_networkx_labels(G, pos, labels=labels)

plt.axis("off")
plt.show()