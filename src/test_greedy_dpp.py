import numpy as np
from greedy_dpp import greedy_dpp

# Create 500 sample poses with 44 values each
rng = np.random.default_rng(42)

poses = rng.normal(size=(500, 44))

# Generate simulated FAISS similarity scores
scores = rng.uniform(0.5, 1.0, size=500)

# Run Greedy DPP to select 20 poses
selected = greedy_dpp(
    poses,
    scores,
    top_k=20
)

# Display results
print("Selected pose indices:", selected)
print("Total recommendations:", len(selected))

# Verify selection
assert len(selected) == 20, "Expected 20 recommendations"
assert len(set(selected)) == 20, "Duplicate poses selected"
assert all(0 <= i < 500 for i in selected)

print("SUCCESS: Greedy DPP selected 20 unique poses!")
