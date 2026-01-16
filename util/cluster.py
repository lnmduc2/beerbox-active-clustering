import numpy as np

# -------------------
# Load clusters
# -------------------
def load_clusters(cluster_file="golden_clusters/clusters.npy"):
    return np.load(cluster_file, allow_pickle=True).item()