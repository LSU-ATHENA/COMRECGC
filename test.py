import torch
import matplotlib.pyplot as plt
import networkx as nx
import pickle

with open("results/mutagenicity/common_recourse/comrecgc_k_5.pkl", "rb") as f:
    comrecK5 = pickle.load(f)
with open("results/mutagenicity/common_recourse/dataset_counterfactuals.pkl", "rb") as f:
    ds_counterfact = pickle.load(f)
with open("results/mutagenicity/common_recourse/fc_problem_comrecgc_k_5.pkl", "rb") as f:
    fc_problem = pickle.load(f)


counterK5 = torch.load("results/mutagenicity/counterfactuals/comrecgc_k_5.pt", weights_only=False)
counter_fc = torch.load("results/mutagenicity/counterfactuals/fc_problem_comrecgc_k_5.pt", weights_only=False)

#PRINT TYPES
print("========PRINT TYPES========")
print(type(comrecK5))
print(type(ds_counterfact))
print(type(fc_problem))
print(type(counterK5))
print(type(counter_fc))

#PRINT ELEMENTS
print("========COMREC_K5 TUPLE ELEMENTS========")
print(comrecK5[0])
print(comrecK5[1])
print(comrecK5[2])

print("========DS_COUNTERFACT TUPLE ELEMENTS========")
print(ds_counterfact[0])
print(ds_counterfact[1])
print(ds_counterfact[2])

print("========FC_PROBLEM TUPLE ELEMENTS========")
print(fc_problem[0])
print(fc_problem[1])
print(fc_problem[2])

print("========COUNTER_K5 DICTIONARY KEYS========")
print(counterK5.keys())

print("========COUNTER_K5 KEY VALUES========")
#print(counterK5.get('graph_map'))
#print(counterK5.get('graph_map').keys())
print(counterK5.get('graph_map').get(4283072812235520972))

#print(counterK5.get('graph_index_map'))
#print(counterK5.get('graph_index_map').keys())
#print(type(counterK5.get('grpah_index_map'))) NONE TYPE

#print(counterK5.get('graph_counterfactual_candidates'))
#print(type(counterK5.get('graph_counterfactual_candidates')))
#print(counterK5.get('graph_counterfactual_candidates')[0])
#print(counterK5.get('MAX_COUNTERFACTUAL_SIZE'))
#print(counterK5.get('traversed_hashes'))
print(counterK5.get('input_graphs_covered'))

print("========COUNTER_FC FIRST ELEMENT========")
print(counter_fc[0])

#PLOTS
plt.plot(comrecK5[0])
plt.show()
plt.plot(comrecK5[1])
plt.show()
plt.plot(comrecK5[2])
plt.show()

plt.plot(ds_counterfact[0])
plt.show()
plt.plot(ds_counterfact[1])
plt.show()
plt.plot(ds_counterfact[2])
plt.show()

plt.plot(fc_problem[0])
plt.show()
plt.plot(fc_problem[1])
plt.show()
plt.plot(fc_problem[2])
plt.show()


data = counterK5.get('graph_map').get(4283072812235520972)[0]
print(data)
graph = pyg_to_nx(data)
plt.figure(figsize=(6, 6))
nx.draw(graph, with_labels=True, node_size=300)
plt.show()
