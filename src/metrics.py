#These metrics are used to evaluate the performance of recommendation systems. They measure how well the recommended items match the relevant items for a user. They assumes that K is positive and recommended items contains no duplicated IDs.

import numpy as np

def precision_at_k(recommended,relevant,k=10):
    recommended=recommended[:k]
    relevant=set(relevant)

    hits=len(set(recommended) & relevant)

    return hits/k

def recall_at_k(recommended,relevant,k=10):
    recommended=recommended[:k]
    relevant=set(relevant)

    if not relevant:
        return 0.0

    hits=len(set(recommended) & relevant)
    return hits/len(relevant)

def hit_rate_at_k(recommended,relevant,k=10):
    recommended=recommended[:k]
    relevant=set(relevant)

    hits=len(set(recommended) & relevant)

    return float(hits>0)

def ndcg_at_k(recommended,relevant,k=10):
    recommended=recommended[:k]
    relevant=set(relevant)

    dcg=0.0

    for i,item in enumerate(recommended):
        if item in relevant:
            dcg+=1/np.log2(i+2)
    ideal_hits=min(len(relevant),k)
    idcg=sum(1/np.log2(i+2) for i in range(ideal_hits))

    if idcg==0:
        return 0.0
    return dcg/idcg