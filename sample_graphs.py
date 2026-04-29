import os
import torch
import random
import matplotlib.pyplot as plt
from reproduce_figure3 import draw_molecule

Input_Path = "results/mutagenicity/counterfactuals/comrecgc_k_5.pt"
Output_Path = "sampled_data"

counterK5 = torch.load(Input_Path, weights_only=False)

covered_data = []

covered = counterK5["input_graphs_covered"]
graph_map = counterK5["graph_map"]

graph_index_map = dict(counterK5["graph_index_map"])
index_to_hash = {v: k for k, v in graph_index_map.items()}

for i, flag in enumerate(covered):
    if flag.item() == 1:

        graph_hash = index_to_hash.get(i)
        if graph_hash is None:
            continue

        graph_entry = graph_map.get(graph_hash)
        if graph_entry is None:
            continue

        data = graph_entry[0]

        # keep both hash + graph
        covered_data.append((graph_hash, data))
print(f"Total covered graphs: {len(covered_data)}")

k = 20
random.seed(42)
sampled = random.sample(covered_data, min(k, len(covered_data)))

print(f"Sampling {len(sampled)} graphs")


graph_hash = covered_data[0][0]
entry = counterK5["graph_map"][graph_hash]

print(type(entry))
print(len(entry))


atom_labels = [
    "C","O","Cl","H","N","F","Br","S","P","I","Na","K","Li","Ca"
]
for idx, (graph_hash, data) in enumerate(sampled):

    fig, ax = plt.subplots(figsize=(4, 4))

    draw_molecule(
        ax,
        data,
        atom_labels=atom_labels,
        title=str(graph_hash)
    )

    out_file = os.path.join(Output_Path, f"graph_{idx}_hash_{graph_hash}.png")

    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close(fig)

    print(f"Saved {out_file}")