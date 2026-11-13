import numpy as np


def greedy_dpp(pose_embeddings, scores, top_k=20):
    """
    Select diverse poses from FAISS candidates.

    pose_embeddings: (N, 44) pose vectors
    scores: (N,) FAISS cosine similarity scores
    top_k: number of recommendations
    """
    poses = np.asarray(pose_embeddings, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
