import os
import torch
import random
import matplotlib.pyplot as plt

from reproduce_figure3 import draw_molecule


Input_Path = "results/mutagenicity/counterfactuals/fc_problem_comrecgc_k_5.pt"
Output_Path = "sampled_data/counterfactuals_with_pred"
k = 20

os.makedirs(Output_Path, exist_ok=True)

graphs = torch.load(Input_Path, weights_only=False)

print(f"Total counterfactual graphs: {len(graphs)}")

random.seed(42)
sampled = random.sample(graphs, min(k, len(graphs)))

print(f"Sampling {len(sampled)} graphs")

atom_labels = [
    "C","O","Cl","H","N","F","Br","S","P","I","Na","K","Li","Ca"
]

for idx, graph in enumerate(sampled):

    fig, ax = plt.subplots(figsize=(4, 4))

    pred = getattr(graph, "pred", None)

    draw_molecule(
        ax,
        graph,
        atom_labels=atom_labels,
        title=f"CF Graph {idx} | pred={pred}"
    )

    out_file = os.path.join(
        Output_Path,
        f"cf_{idx}_pred_{pred}.png"
    )

    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close(fig)

    print(f"Saved {out_file}")