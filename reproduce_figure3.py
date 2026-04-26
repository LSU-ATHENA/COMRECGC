"""
Reproduce Figure 3 from the COMRECGC paper (arXiv:2505.07081).

Figure 3 shows a common recourse on the Mutagenicity dataset:
adding two Hydrogen atoms transforms mutagenic input graphs (left)
into non-mutagenic counterfactual graphs (right).

Note: The paper's caption mentions "removing two Hydrogen and one Carbon",
but the actual recourse is adding 2 Hydrogen (the counterfactual has 2 more H).

The 4 graphs are from the Mutagenicity TUDataset (filtered, 4308 graphs):
  Row 1: graph #609  (17C, 7O, 12H, mutagenic)  -> graph #1032 (17C, 7O, 14H, non-mutagenic)
  Row 2: graph #3369 (17C, 6O, 12H, mutagenic)  -> graph #3171 (17C, 6O, 14H, non-mutagenic)
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_networkx, degree, subgraph
from itertools import combinations

from data import load_dataset, Mutagenicity
from gnn import load_trained_gnn, load_trained_prediction

# Known atom labels for the Mutagenicity TUDataset (14 original labels).
# After filtering to frequency > 50, typically 10 remain.
# The original 14 labels in order are:
MUTAGENICITY_FULL_ATOM_LABELS = ['C', 'O', 'Cl', 'H', 'N', 'F', 'Br', 'S', 'P', 'I', 'Na', 'K', 'Li', 'Ca']

# Colors for atoms (CPK-ish coloring)
ATOM_COLORS = {
    'C': '#404040',   # dark gray
    'O': '#FF0000',   # red
    'Cl': '#00FF00',  # green
    'H': '#FFFFFF',   # white
    'N': '#0000FF',   # blue
    'F': '#90E050',   # light green
    'Br': '#A62929',  # dark red
    'S': '#FFFF30',   # yellow
    'P': '#FF8000',   # orange
    'I': '#940094',   # purple
    'Na': '#AB5CF2',  # violet
    'K': '#8F40D4',   # dark violet
    'Li': '#CC80FF',  # light violet
    'Ca': '#3DFF00',  # bright green
}


def discover_atom_mapping(dataset):
    """Discover which of the 14 original atom labels survived the frequency > 50 filter."""
    # The dataset filters atoms_to_keep = torch.where(x_all > 50)[0]
    # from the original TUDataset. We need to figure out which indices those are.
    # We can infer this from the number of features.
    num_features = dataset[0].x.shape[1]
    print(f"Number of atom features (after filtering): {num_features}")

    # Load the raw TUDataset to find which atoms were kept
    from torch_geometric.datasets import TUDataset
    import tempfile, os
    tmpdir = tempfile.mkdtemp()
    raw = TUDataset(root=os.path.join(tmpdir, 'tudataset'), name='Mutagenicity')

    x_all = []
    for graph in raw:
        x_all.append(graph.x.sum(dim=0))
    x_all = torch.stack(x_all).sum(dim=0)
    atoms_to_keep = torch.where(x_all > 50)[0]

    kept_labels = [MUTAGENICITY_FULL_ATOM_LABELS[i] for i in atoms_to_keep.tolist()]
    print(f"Kept atom labels: {kept_labels}")
    print(f"Index mapping: {dict(enumerate(kept_labels))}")

    # Cleanup
    import shutil
    shutil.rmtree(tmpdir)

    return kept_labels


def get_full_composition(graph, atom_labels):
    """Get full atom composition string for a graph."""
    labels = torch.argmax(graph.x, dim=1)
    counts = {}
    for i in range(len(atom_labels)):
        c = (labels == i).sum().item()
        if c > 0:
            counts[atom_labels[i]] = c
    parts = [f"{v}{k}" for k, v in counts.items()]
    return ", ".join(parts) + f" ({graph.num_nodes} nodes, {graph.edge_index.shape[1]//2} edges)"


@torch.no_grad()
def predict_single(model, graph, device):
    """Get GNN prediction for a single graph. Returns predicted class."""
    model.eval()
    batch = Batch.from_data_list([graph]).to(device)
    _, _, logits = model(batch)
    pred = torch.argmax(logits, dim=1).item()
    prob = torch.exp(logits)[0, 1].item()  # probability of class 1 (non-mutagenic)
    return pred, prob


def get_atom_label(node_features, atom_labels):
    """Convert one-hot node feature to atom label string."""
    idx = torch.argmax(node_features).item()
    return atom_labels[idx]


def remove_nodes(graph, node_indices):
    """Remove specified nodes from a graph and return the new graph."""
    num_nodes = graph.num_nodes
    keep = sorted(set(range(num_nodes)) - set(node_indices))
    if len(keep) == 0:
        return None
    keep_tensor = torch.LongTensor(keep)
    new_edge_index, _ = subgraph(keep_tensor, graph.edge_index, relabel_nodes=True, num_nodes=num_nodes)
    new_x = graph.x[keep_tensor]
    new_graph = Data(
        x=new_x,
        edge_index=new_edge_index,
        num_nodes=len(keep),
        y=graph.y
    )
    return new_graph



def find_recourse_candidates(graphs, preds, model, atom_labels, device, max_graphs=2500):
    """
    Find mutagenic graphs where removing 2H flips the prediction.
    Targets molecules with only C, O, H atoms.
    First molecule should have ~7O, 17C, 12H (36 nodes).
    Second molecule should have ~7O, 17C, 14H (38 nodes).
    Returns list of (original_idx, original_graph, counterfactual_graph, removed_nodes_info).
    """
    h_idx = atom_labels.index('H')
    c_idx = atom_labels.index('C')
    o_idx = atom_labels.index('O')
    allowed_atoms = {c_idx, h_idx, o_idx}

    mutagenic_indices = torch.where(preds == 0)[0].tolist()
    print(f"Total mutagenic graphs: {len(mutagenic_indices)}")

    candidates = []
    checked = 0

    for graph_idx in mutagenic_indices:
        if checked >= max_graphs:
            break

        graph = graphs[graph_idx]
        node_labels = torch.argmax(graph.x, dim=1)

        # Only consider molecules made of C, O, H
        unique_atoms = set(node_labels.tolist())
        if not unique_atoms.issubset(allowed_atoms):
            continue

        h_nodes = (node_labels == h_idx).nonzero(as_tuple=True)[0].tolist()
        c_nodes = (node_labels == c_idx).nonzero(as_tuple=True)[0].tolist()
        o_nodes = (node_labels == o_idx).nonzero(as_tuple=True)[0].tolist()

        if len(h_nodes) < 2:
            continue

        checked += 1

        # Try all combinations of 2H removal
        found = False
        for h_pair in combinations(h_nodes, 2):
            nodes_to_remove = list(h_pair)
            new_graph = remove_nodes(graph, nodes_to_remove)
            if new_graph is None or new_graph.num_nodes < 2:
                continue

            new_pred, new_prob = predict_single(model, new_graph, device)
            if new_pred != 0:  # flipped to non-mutagenic
                removed_info = {
                    'h_nodes': list(h_pair),
                    'new_prob': new_prob,
                    'composition': f"{len(c_nodes)}C, {len(o_nodes)}O, {len(h_nodes)}H"
                }
                candidates.append((graph_idx, graph, new_graph, removed_info))
                found = True
                break

        if len(candidates) >= 20:
            break

    print(f"Found {len(candidates)} candidates (checked {checked} graphs)")
    return candidates


def draw_molecule(ax, graph, atom_labels, title, highlight_nodes=None):
    """Draw a molecular graph on the given axes."""
    G = to_networkx(graph, to_undirected=True)
    node_labels_list = [get_atom_label(graph.x[i], atom_labels) for i in range(graph.num_nodes)]

    # Layout
    pos = nx.kamada_kawai_layout(G)

    # Node colors
    node_colors = []
    edge_colors = []
    node_edge_colors = []
    for i in range(graph.num_nodes):
        label = node_labels_list[i]
        color = ATOM_COLORS.get(label, '#CCCCCC')
        node_colors.append(color)
        if highlight_nodes and i in highlight_nodes:
            node_edge_colors.append('red')
        else:
            node_edge_colors.append('black')

    # Draw edges
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#888888', width=1.5)

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors,
                           node_size=300,
                           edgecolors=node_edge_colors,
                           linewidths=[2.5 if highlight_nodes and i in highlight_nodes else 1.0
                                       for i in range(graph.num_nodes)])

    # Draw labels
    label_dict = {i: node_labels_list[i] for i in range(graph.num_nodes)}
    text_colors = {}
    for i, label in enumerate(node_labels_list):
        # Use white text on dark backgrounds
        text_colors[i] = 'white' if label in ('C', 'N', 'Br') else 'black'

    for node, (x, y) in pos.items():
        ax.text(x, y, label_dict[node],
                fontsize=8, fontweight='bold',
                ha='center', va='center',
                color=text_colors[node])

    ax.set_title(title, fontsize=11, pad=10)
    ax.axis('off')



def plot_figure3(candidates, atom_labels, num_examples=2):
    """
    Plot Figure 3: mutagenic input graphs on the left, non-mutagenic counterfactuals on the right.
    Shows `num_examples` pairs.
    """
    # Pick the best candidates (larger molecules preferred, as noted in the paper)
    candidates_sorted = sorted(candidates, key=lambda c: c[1].num_nodes, reverse=True)
    selected = candidates_sorted[:num_examples]

    fig, axes = plt.subplots(num_examples, 2, figsize=(12, 5 * num_examples))
    if num_examples == 1:
        axes = axes.reshape(1, 2)

    for row, (graph_idx, orig_graph, cf_graph, info) in enumerate(selected):
        # Left: mutagenic input graph with removed nodes highlighted
        highlight = info['h_nodes']
        draw_molecule(axes[row, 0], orig_graph, atom_labels,
                      f'Mutagenic (graph #{graph_idx}, {info["composition"]})',
                      highlight_nodes=highlight)

        # Right: non-mutagenic counterfactual
        draw_molecule(axes[row, 1], cf_graph, atom_labels,
                      f'Non-mutagenic (after removing 2H)')

    # Add legend
    legend_elements = [
        mpatches.Patch(facecolor='red', edgecolor='red', label='Removed nodes (2H)')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=1, fontsize=10,
               bbox_to_anchor=(0.5, 0.02))

    fig.suptitle('Figure 3: Common Recourse on Mutagenicity â€” Removing 2 Hydrogen',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig('figure3.png', dpi=150, bbox_inches='tight')
    plt.savefig('figure3.pdf', bbox_inches='tight')
    print("Saved figure3.png and figure3.pdf")
    plt.show()


def main():
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load dataset
    print("Loading Mutagenicity dataset...")
    graphs = load_dataset('mutagenicity')

    # Discover atom mapping
    print("Discovering atom label mapping...")
    atom_labels = discover_atom_mapping(graphs)

    # Load GNN model and predictions
    print("Loading GNN model and predictions...")
    model = load_trained_gnn('mutagenicity', device).eval()
    preds = load_trained_prediction('mutagenicity', device).cpu()

    # Figure 3 specific graphs
    # Row 1: mutagenic (17C,7O,12H) -> non-mutagenic (17C,7O,14H)
    # Row 2: mutagenic (17C,6O,12H) -> non-mutagenic (17C,6O,14H)
    # The common recourse is adding 2 Hydrogen atoms.
    pairs = [
        (609, 1032),   # row 1: mutagenic -> non-mutagenic
        (3369, 3171),  # row 2: mutagenic -> non-mutagenic
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    for row, (mut_idx, nonmut_idx) in enumerate(pairs):
        mut_graph = graphs[mut_idx]
        nonmut_graph = graphs[nonmut_idx]

        mut_comp = get_full_composition(mut_graph, atom_labels)
        nonmut_comp = get_full_composition(nonmut_graph, atom_labels)

        print(f"Row {row+1}:")
        print(f"  Mutagenic   graph #{mut_idx}: {mut_comp}")
        print(f"  Non-mutagen graph #{nonmut_idx}: {nonmut_comp}")

        draw_molecule(axes[row, 0], mut_graph, atom_labels,
                      f'Mutagenic â€” graph #{mut_idx}\n{mut_comp}')
        draw_molecule(axes[row, 1], nonmut_graph, atom_labels,
                      f'Non-mutagenic â€” graph #{nonmut_idx}\n{nonmut_comp}')

    fig.suptitle('Figure 3: Common Recourse on Mutagenicity â€” Adding 2 Hydrogen',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.savefig('figure3.png', dpi=150, bbox_inches='tight')
    plt.savefig('figure3.pdf', bbox_inches='tight')
    print("Saved figure3.png and figure3.pdf")


if __name__ == '__main__':
    main()
