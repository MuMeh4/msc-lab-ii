"""
Module for semantic grouping and clustering of (Agent, Verb, Patient) triplets.
Supports three clustering methods:
  1. Agglomerative / Hierarchical clustering (cosine distance threshold or fixed n_clusters)
  2. K-Means clustering (fixed k or auto-selected k via silhouette score)
  3. Graph-based / Community detection clustering (threshold-based semantic communities)

For each group, the medoid (triplet with highest cosine similarity to the cluster centroid)
is selected as the representative 'best' triplet.
"""

import sys

# Suppress torchvision warnings/incompatibilities if sentence_transformers imports it
sys.modules.setdefault("torchvision", None)

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from src.config import DEFAULT_RANDOM_SEED
from src.triplet_verification import get_embedding_model, triplet_to_string


def cluster_agglomerative(
    embeddings: np.ndarray,
    distance_threshold: Optional[float] = 0.35,
    n_clusters: Optional[int] = None,
    linkage: str = "average",
) -> np.ndarray:
    """
    Cluster normalized embeddings using Agglomerative (hierarchical) clustering with cosine distance.

    Args:
        embeddings (np.ndarray): Normalized embedding vectors (N, D).
        distance_threshold (float, optional): Maximum cosine distance (1 - similarity) between clusters.
            Default is 0.35 (corresponds to cosine similarity ~0.65).
        n_clusters (int, optional): Explicit number of clusters. If specified, distance_threshold is ignored.
        linkage (str): Linkage criterion ('average', 'complete', 'single'). Default is 'average'.

    Returns:
        np.ndarray: Cluster labels for each embedding.
    """
    if n_clusters is not None:
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage=linkage,
        )
    else:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="cosine",
            linkage=linkage,
        )

    return clustering.fit_predict(embeddings)


def cluster_kmeans(
    embeddings: np.ndarray,
    n_clusters: Optional[int] = None,
    min_k: int = 2,
    max_k: int = 10,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """
    Cluster normalized embeddings using K-Means.

    Args:
        embeddings (np.ndarray): Normalized embedding vectors (N, D).
        n_clusters (int, optional): Fixed number of clusters.
            If None, evaluates silhouette scores between min_k and min(max_k, n_samples - 1)
            to automatically select the best k.
        min_k (int): Minimum k to search when auto-selecting.
        max_k (int): Maximum k to search when auto-selecting.
        random_state (int): Random seed for reproducibility.

    Returns:
        np.ndarray: Cluster labels for each embedding.
    """
    n_samples = embeddings.shape[0]
    if n_samples <= 2:
        return np.zeros(n_samples, dtype=int)

    if n_clusters is None:
        upper_k = min(max_k, n_samples - 1)
        if upper_k < min_k:
            best_k = min_k
        else:
            best_score = -1.0
            best_k = min_k
            for k in range(min_k, upper_k + 1):
                km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
                labels = km.fit_predict(embeddings)
                if len(set(labels)) > 1:
                    score = silhouette_score(embeddings, labels, metric="cosine")
                    if score > best_score:
                        best_score = score
                        best_k = k
        n_clusters = best_k

    n_clusters = min(n_clusters, n_samples)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    return km.fit_predict(embeddings)


def cluster_graph(
    embeddings: np.ndarray,
    similarity_threshold: float = 0.65,
    min_community_size: int = 1,
) -> np.ndarray:
    """
    Cluster embeddings using fast semantic community detection (threshold-based graph clustering).

    Args:
        embeddings (np.ndarray): Normalized embedding vectors (N, D).
        similarity_threshold (float): Minimum cosine similarity to connect elements. Default 0.65.
        min_community_size (int): Minimum size of a community.

    Returns:
        np.ndarray: Cluster labels for each embedding.
    """
    try:
        from sentence_transformers import util

        communities = util.community_detection(
            embeddings,
            threshold=similarity_threshold,
            min_community_size=min_community_size,
        )
        labels = np.full(embeddings.shape[0], -1, dtype=int)
        for cluster_id, cluster_indices in enumerate(communities):
            for idx in cluster_indices:
                labels[idx] = cluster_id

        # Assign singleton cluster IDs to any remaining unassigned elements
        next_id = len(communities)
        for idx in range(len(labels)):
            if labels[idx] == -1:
                labels[idx] = next_id
                next_id += 1

        return labels
    except Exception:
        # Fallback to connected components on cosine similarity adjacency matrix
        from scipy.sparse import csgraph

        sim_mat = cosine_similarity(embeddings)
        adj_matrix = (sim_mat >= similarity_threshold).astype(int)
        _, labels = csgraph.connected_components(adj_matrix, directed=False)
        return labels


def _find_cluster_medoid(
    cluster_embeddings: np.ndarray,
    cluster_indices: List[int],
) -> Tuple[int, float, float]:
    """
    Finds the medoid (triplet closest to cluster centroid) within a cluster.

    Returns:
        tuple: (best_overall_index, similarity_to_centroid, mean_coherence)
    """
    n_members = len(cluster_indices)
    if n_members == 1:
        return cluster_indices[0], 1.0, 1.0

    # Calculate normalized centroid
    centroid = np.mean(cluster_embeddings, axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid = centroid / norm

    # Similarities of each member to the centroid
    centroid_sims = np.dot(cluster_embeddings, centroid)
    best_local_idx = int(np.argmax(centroid_sims))
    best_overall_idx = cluster_indices[best_local_idx]
    best_sim = float(centroid_sims[best_local_idx])

    # Cluster coherence: average pairwise similarity
    pairwise_sims = cosine_similarity(cluster_embeddings)
    mean_coherence = float((np.sum(pairwise_sims) - n_members) / (n_members * (n_members - 1)))

    return best_overall_idx, best_sim, mean_coherence


def group_triplets(
    triplets: List[Union[Dict[str, str], List[str], Tuple[str, ...], str]],
    model: Optional[SentenceTransformer] = None,
    method: str = "agglomerative",
    distance_threshold: float = 0.35,
    n_clusters: Optional[int] = None,
    similarity_threshold: float = 0.65,
    min_community_size: int = 1,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Groups triplets using semantic embeddings and one of three clustering methods:
      - 'agglomerative': Hierarchical clustering with cosine distance threshold.
      - 'kmeans': K-Means clustering (with optional auto-k via silhouette score).
      - 'graph' / 'community': Graph community detection using cosine similarity threshold.

    Identifies the best (medoid) triplet for each group.

    Args:
        triplets: List of (Agent, Verb, Patient) triplets.
        model (SentenceTransformer, optional): Embedding model. If None, loads default.
        method (str): 'agglomerative', 'kmeans', or 'graph'. Default is 'agglomerative'.
        distance_threshold (float): Distance threshold for agglomerative clustering (default: 0.35).
        n_clusters (int, optional): Fixed cluster count (for kmeans or agglomerative).
        similarity_threshold (float): Minimum similarity threshold for graph clustering (default: 0.65).
        min_community_size (int): Minimum community size for graph clustering (default: 1).
        random_state (int): Random seed for reproducibility.

    Returns:
        dict with:
            - method (str): Clustering method used.
            - num_groups (int): Number of discovered groups.
            - best_triplets (list): The list of best representative triplets (one per group).
            - groups (list of dict): Detailed group information including members, size, and coherence.
    """
    if not triplets:
        return {
            "method": method,
            "num_groups": 0,
            "best_triplets": [],
            "groups": [],
        }

    if model is None:
        model = get_embedding_model()

    # Convert all triplets to natural language strings
    triplet_strings = [triplet_to_string(t) for t in triplets]

    # Compute normalized embeddings
    embeddings = model.encode(triplet_strings, convert_to_numpy=True, normalize_embeddings=True)

    # Apply selected clustering algorithm
    norm_method = method.lower().strip()
    if norm_method in ["agglomerative", "hierarchical"]:
        labels = cluster_agglomerative(
            embeddings,
            distance_threshold=distance_threshold,
            n_clusters=n_clusters,
        )
    elif norm_method in ["kmeans", "k-means"]:
        labels = cluster_kmeans(
            embeddings,
            n_clusters=n_clusters,
            random_state=random_state,
        )
    elif norm_method in ["graph", "community", "community_detection"]:
        labels = cluster_graph(
            embeddings,
            similarity_threshold=similarity_threshold,
            min_community_size=min_community_size,
        )
    else:
        raise ValueError(
            f"Unsupported clustering method: '{method}'. Choose from 'agglomerative', 'kmeans', or 'graph'."
        )

    # Aggregate clusters
    unique_labels = sorted(list(set(labels)))
    groups_list: List[Dict[str, Any]] = []

    for cluster_id in unique_labels:
        member_indices = [i for i, lbl in enumerate(labels) if lbl == cluster_id]
        cluster_embeddings = embeddings[member_indices]

        best_idx, best_sim, coherence = _find_cluster_medoid(cluster_embeddings, member_indices)

        member_triplets = [triplets[i] for i in member_indices]
        member_strings = [triplet_strings[i] for i in member_indices]

        groups_list.append(
            {
                "cluster_id": int(cluster_id),
                "best_triplet": triplets[best_idx],
                "best_triplet_str": triplet_strings[best_idx],
                "best_triplet_similarity": best_sim,
                "coherence": coherence,
                "size": len(member_indices),
                "triplets": member_triplets,
                "triplet_strings": member_strings,
            }
        )

    # Sort groups by size in descending order
    groups_list.sort(key=lambda g: g["size"], reverse=True)

    # Re-index cluster_id after sorting for clean presentation
    for i, g in enumerate(groups_list):
        g["display_id"] = i + 1

    best_triplets = [g["best_triplet"] for g in groups_list]

    return {
        "method": norm_method,
        "num_groups": len(groups_list),
        "best_triplets": best_triplets,
        "groups": groups_list,
    }


def get_best_triplets_per_group(
    triplets: List[Union[Dict[str, str], List[str], Tuple[str, ...], str]],
    model: Optional[SentenceTransformer] = None,
    method: str = "agglomerative",
    **kwargs,
) -> List[Union[Dict[str, str], List[str], Tuple[str, ...], str]]:
    """
    Convenience function that groups triplets and directly returns only the list
    of best (medoid) triplets, one for each group.
    """
    result = group_triplets(triplets=triplets, model=model, method=method, **kwargs)
    return result["best_triplets"]


def get_groupes_with_multiple_members(
    triplets: List[Union[Dict[str, str], List[str], Tuple[str, ...], str]],
    model: Optional[SentenceTransformer] = None,
    method: str = "agglomerative",
    **kwargs,
) -> List[Union[Dict[str, str], List[str], Tuple[str, ...], str]]:
    """
    Convenience function that groups triplets and directly returns only the best (medoid) triplets
    of groups with more than one member.
    """
    result = group_triplets(triplets=triplets, model=model, method=method, **kwargs)
    return [g["best_triplet"] for g in result["groups"] if g["size"] > 1]


# Backward compatibility alias
get_only_groupes_with_multiple_members = get_groupes_with_multiple_members


def get_groups_top_k_by_size(
    triplets: List[Union[Dict[str, str], List[str], Tuple[str, ...], str]],
    k: int = 5,
    model: Optional[SentenceTransformer] = None,
    method: str = "agglomerative",
    **kwargs,
) -> List[Dict[str, Any]]:
    """
    Convenience function that groups triplets and returns the top-k largest groups
    (with their best triplet and members).
    """
    result = group_triplets(triplets=triplets, model=model, method=method, **kwargs)
    return result["groups"][:k]


def print_triplet_groups(grouping_result: Dict[str, Any], show_all_members: bool = True) -> None:
    """
    Prints a human-readable summary of the triplet grouping results.
    """
    method = grouping_result.get("method", "N/A")
    num_groups = grouping_result.get("num_groups", 0)
    groups = grouping_result.get("groups", [])

    print("\n" + "=" * 80)
    print(f"TRIPLET GROUPING RESULTS (Method: {method.upper()} | Groups: {num_groups})")
    print("=" * 80)

    for g in groups:
        d_id = g.get("display_id", g.get("cluster_id"))
        size = g["size"]
        best_str = g["best_triplet_str"]
        coherence = g.get("coherence", 1.0)
        print(f"\nGroup #{d_id} (Size: {size}, Coherence: {coherence:.3f}):")
        print(f"  ★ Best Representative: \"{best_str}\"")

        if show_all_members and size > 1:
            print("  Members:")
            for s in g["triplet_strings"]:
                marker = "  ->" if s == best_str else "    "
                print(f"    {marker} \"{s}\"")

    print("\n" + "-" * 80)
    print(f"Total Best Triplets Extracted: {len(grouping_result.get('best_triplets', []))}")
    print("-" * 80 + "\n")


def compare_clustering_methods(
    triplets: List[Union[Dict[str, str], List[str], Tuple[str, ...], str]],
    model: Optional[SentenceTransformer] = None,
    distance_threshold: float = 0.35,
    similarity_threshold: float = 0.65,
    kmeans_clusters: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Runs and compares all three clustering methods (Agglomerative, K-Means, Graph)
    on the provided triplets, printing a side-by-side comparison.

    Returns:
        dict: Mapping from method name ('agglomerative', 'kmeans', 'graph') to its grouping result.
    """
    if model is None:
        model = get_embedding_model()

    results = {}

    print("\n" + "#" * 80)
    print("RUNNING COMPARISON OF ALL 3 TRIPLET GROUPING METHODS")
    print("#" * 80)

    # 1. Agglomerative
    res_agg = group_triplets(
        triplets,
        model=model,
        method="agglomerative",
        distance_threshold=distance_threshold,
    )
    results["agglomerative"] = res_agg
    print_triplet_groups(res_agg, show_all_members=True)

    # 2. K-Means
    res_km = group_triplets(
        triplets,
        model=model,
        method="kmeans",
        n_clusters=kmeans_clusters,
    )
    results["kmeans"] = res_km
    print_triplet_groups(res_km, show_all_members=True)

    # 3. Graph / Community
    res_graph = group_triplets(
        triplets,
        model=model,
        method="graph",
        similarity_threshold=similarity_threshold,
    )
    results["graph"] = res_graph
    print_triplet_groups(res_graph, show_all_members=True)

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON")
    print("=" * 80)
    print(f"Total input triplets: {len(triplets)}")
    for name, res in results.items():
        print(f"  - {name.capitalize():<15}: {res['num_groups']} groups -> {len(res['best_triplets'])} best triplets")
    print("=" * 80 + "\n")

    return results
