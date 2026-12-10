"""
Greedy DPP reranking. Picks candidates that are relevant to the scene and different from each other.

greedy_dpp() spreads the picks apart by pose, for a photo with a person.
greedy_dpp_background_only() spreads them apart by background, for a photo with no person.
"""
import numpy as np


def _quality_weighted_kernel(features, scores):
    """
    Build the DPP kernel from candidate vectors and their FAISS scores.

    Args:
        features (np.ndarray): One vector per candidate, shape (N, D).
        scores (np.ndarray): FAISS similarity of each candidate, shape (N,).

    Returns:
        tuple: The (N, N) kernel and the number of candidates N.
    """
    features = np.asarray(features, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] < 1:
        raise ValueError(
            "features must have shape (N, D) with D at least 1. "
            f"Got {tuple(features.shape)}."
        )
    if scores.shape != (features.shape[0],):
        raise ValueError(
            "scores must have one value per candidate. "
            f"Got {tuple(scores.shape)} for {features.shape[0]} candidates."
        )
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(scores)):
        raise ValueError("features and scores must contain only finite values.")

    candidate_count = features.shape[0]
    if candidate_count == 0:
        return features, candidate_count

    squared_norms = np.sum(features * features, axis=1)
    squared_distances = (
        squared_norms[:, None] + squared_norms[None, :] - 2 * features @ features.T
    )
    np.maximum(squared_distances, 0, out=squared_distances)

    # Similarity from 1 (same) toward 0 (far apart). The median distance sets the scale
    distances = squared_distances[np.triu_indices(candidate_count, k=1)]
    nonzero_distances = distances[distances > 0]
    bandwidth = np.median(nonzero_distances) if nonzero_distances.size else 1.0
    similarities = np.exp(-squared_distances / bandwidth)

    # Better FAISS matches get larger weights, with the best match at 1
    qualities = np.exp(scores - np.max(scores))
    kernel = qualities[:, None] * similarities * qualities[None, :]
    kernel.flat[::candidate_count + 1] += 1e-8   # keeps the kernel invertible
    return kernel, candidate_count


def _greedy_select(kernel, candidate_count, top_k):
    """
    Pick candidates one at a time, each time taking the one that adds the most variety.

    Args:
        kernel (np.ndarray): Kernel from _quality_weighted_kernel, shape (N, N).
        candidate_count (int): Number of candidates N.
        top_k (int): How many to pick.

    Returns:
        np.ndarray: Candidate indices in the order they were picked.
    """
    selection_count = min(top_k, candidate_count)
    factor = np.zeros((candidate_count, selection_count), dtype=np.float64)
    # How much each candidate would still add, given the picks so far
    residuals = np.diag(kernel).copy()
    selected = np.empty(selection_count, dtype=np.intp)

    for step in range(selection_count):
        candidate = int(np.argmax(residuals))
        pivot = residuals[candidate]
        # Stop early once no candidate adds anything new
        if pivot <= np.finfo(np.float64).eps:
            return selected[:step]

        selected[step] = candidate
        if step + 1 == selection_count:
            break

        # Remove what the new pick already covers from every other candidate
        projection = kernel[:, candidate] - factor[:, :step] @ factor[candidate, :step]
        factor[:, step] = projection / np.sqrt(pivot)
        residuals -= factor[:, step] ** 2
        np.maximum(residuals, 0, out=residuals)
        residuals[candidate] = 0

    return selected


def greedy_dpp_background_only(background_embeddings, scores, top_k=20):
    """
    Pick candidates that are relevant and have different backgrounds.

    Used for a photo with no person, so it never looks at a pose.

    Args:
        background_embeddings (np.ndarray): Scene vector of each candidate, shape (N, 1024).
        scores (np.ndarray): FAISS similarity of each candidate, shape (N,).
        top_k (int): How many to keep. Default 20.

    Returns:
        np.ndarray: Candidate indices in the order they were picked.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive int. Got {top_k!r}.")

    embeddings = np.asarray(background_embeddings, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if embeddings.shape[0] == 0:
        if embeddings.ndim != 2:
            raise ValueError(
                "background_embeddings must have shape (N, D) with D at least 1."
            )
        if scores.shape != (0,):
            raise ValueError("scores must have one value per candidate.")
        return np.empty(0, dtype=np.intp)

    kernel, candidate_count = _quality_weighted_kernel(embeddings, scores)
    return _greedy_select(kernel, candidate_count, top_k)


# Shorter name for the same function
greedy_dpp_background = greedy_dpp_background_only


def greedy_dpp(pose_embeddings, scores, top_k=20):
    """
    Pick poses that are relevant and different from each other.

    Used for a photo with a person.

    Args:
        pose_embeddings (np.ndarray): Pose of each candidate, shape (N, 44).
        scores (np.ndarray): FAISS similarity of each candidate, shape (N,).
        top_k (int): How many to keep. Default 20.

    Returns:
        np.ndarray: Candidate indices in the order they were picked.
    """
    poses = np.asarray(pose_embeddings, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive int. Got {top_k!r}.")
    if poses.ndim != 2 or poses.shape[1] < 1:
        raise ValueError(
            "pose_embeddings must have shape (N, D) with D at least 1. "
            f"Got {tuple(poses.shape)}."
        )
    if scores.shape != (poses.shape[0],):
        raise ValueError(
            "scores must have one value per pose. "
            f"Got {tuple(scores.shape)} for {poses.shape[0]} poses."
        )
    if not np.all(np.isfinite(poses)) or not np.all(np.isfinite(scores)):
        raise ValueError("pose_embeddings and scores must contain only finite values.")
    if poses.shape[0] == 0:
        return np.empty(0, dtype=np.intp)

    candidate_count = poses.shape[0]
    squared_norms = np.sum(poses * poses, axis=1)
    squared_distances = (
        squared_norms[:, None] + squared_norms[None, :] - 2 * poses @ poses.T
    )
    np.maximum(squared_distances, 0, out=squared_distances)

    # Similarity from 1 (same) toward 0 (far apart). The median distance sets the scale
    distances = squared_distances[np.triu_indices(candidate_count, k=1)]
    nonzero_distances = distances[distances > 0]
    bandwidth = np.median(nonzero_distances) if nonzero_distances.size else 1.0
    similarities = np.exp(-squared_distances / bandwidth)

    # Better FAISS matches get larger weights, with the best match at 1
    qualities = np.exp(scores - np.max(scores))
    kernel = qualities[:, None] * similarities * qualities[None, :]
    kernel.flat[::candidate_count + 1] += 1e-8   # keeps the kernel invertible

    selection_count = min(top_k, candidate_count)
    factor = np.zeros((candidate_count, selection_count), dtype=np.float64)
    # How much each candidate would still add, given the picks so far
    residuals = np.diag(kernel).copy()
    selected = np.empty(selection_count, dtype=np.intp)

    for step in range(selection_count):
        candidate = int(np.argmax(residuals))
        pivot = residuals[candidate]
        # Stop early once no candidate adds anything new
        if pivot <= np.finfo(np.float64).eps:
            return selected[:step]

        selected[step] = candidate
        if step + 1 == selection_count:
            break

        # Remove what the new pick already covers from every other candidate
        projection = kernel[:, candidate] - factor[:, :step] @ factor[candidate, :step]
        factor[:, step] = projection / np.sqrt(pivot)
        residuals -= factor[:, step] ** 2
        np.maximum(residuals, 0, out=residuals)
        residuals[candidate] = 0

    return selected
