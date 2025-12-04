# NeuroGit Prototype Walkthrough

We have successfully built and verified the core engine of **NeuroGit**.
This prototype demonstrates the **Canonical Alignment Protocol**, proving that we can merge two neural networks that have "drifted" in weight space (via permutation) but are semantically identical.

## 🏃‍♂️ How to Run the Demo

```bash
# 1. Install dependencies (if you haven't already)
python3 -m pip install torch numpy scipy

# 2. Run the demo script
python3 neurogit/cli.py demo
```

## 📊 The Results (Proof of Invention)

When we run the demo, we simulate a scenario where **Model B** is a copy of **Model A** but with its neurons scrambled (permuted).

### 1. The Problem: Naive Merging Fails
If we try to average them directly (`0.5*A + 0.5*B`), the result is garbage because the neurons don't line up.
```
[3] Attempting Naive Merge (0.5*A + 0.5*B)...
    -> Naive Merge Output Difference: 4.195996 (FAILURE)
```

### 2. The Solution: NeuroGit Merging Works
NeuroGit uses the **Hungarian Algorithm** to find the optimal permutation to align B back to A before merging.
```
[4] Attempting NeuroGit Merge (Align -> Merge)...
    -> Calculating optimal permutation (Hungarian Algorithm)...
    -> Aligning Model B to Model A...
    -> NeuroGit Merge Output Difference: 0.000000 (SUCCESS)
```

## 🧠 Code Structure

*   `neurogit/core/alignment.py`: Contains the `find_permutation` function (The "Invention").
*   `neurogit/core/merging.py`: Contains the logic to apply permutations to weights.
*   `neurogit/demo.py`: The verification script.

## ✅ Conclusion
The prototype confirms that **Permutation Invariance Alignment** is feasible and effective. This code serves as the technical proof-of-concept for the claims made in the whitepaper.
