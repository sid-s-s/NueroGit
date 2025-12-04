# NeuroGit 🧠🔀

> **Semantic Version Control for Neural Networks**
> *Treat intelligence like code. Branch, diff, and merge skills without retraining.*

## 📖 Overview

NeuroGit is a distributed version control system designed specifically for Deep Learning models. Unlike standard Git, which treats model weights as large binary blobs, NeuroGit understands the **semantic structure** of neural networks. It enables:

*   **Semantic Merging**: Combine a "Medical Fine-tune" branch with a "Legal Fine-tune" branch into a single model that knows both.
*   **Gradient Patching**: Distribute model updates as tiny, low-rank "diffs" instead of multi-gigabyte files.
*   **Conflict Resolution**: Detect when two training runs are fighting for the same critical neurons.

## 🛠 Tech Stack

NeuroGit is built for performance and interoperability.

*   **Core Engine**: **Rust** 🦀
    *   Used for the CLI, file system management, and the heavy lifting of weight permutation algorithms.
    *   *Why?* Zero-cost abstractions and memory safety are critical when manipulating 100GB+ model files in RAM.
*   **ML Bindings**: **Python** + **PyTorch / JAX** 🐍
    *   Used for computing gradients, running forward passes (for calibration), and calculating Fisher Information Matrices.
    *   *Why?* Native integration with the existing AI ecosystem.
*   **Storage Backend**: **Content-Addressable Storage (CAS)**
    *   Chunks model weights into deduplicated blocks (hashed via BLAKE3).
    *   Similar to Git's object store but optimized for float32 arrays.

## ⚙️ How It Works: The Algorithms

### 1. The "Diff" (Low-Rank Decomposition)
When you run `neurogit commit`, we don't save the new weights $W_{new}$. We calculate the delta $\Delta W = W_{new} - W_{old}$.
To save space, we apply **Singular Value Decomposition (SVD)** to approximate $\Delta W$ as two smaller matrices $A$ and $B$:
$$ \Delta W \approx A \times B $$
This is effectively an automatic **LoRA (Low-Rank Adapter)** extraction.

### 2. The "Merge" (Canonical Alignment)
Merging two neural networks is hard because of **Permutation Invariance**. Neuron 5 in Layer 3 of Model A might correspond to Neuron 12 in Layer 3 of Model B.

**Algorithm: The Canonical Alignment Protocol (CAP)**
1.  **Activation Matching**: We run a small "calibration dataset" through both models and record the activation signatures of every neuron.
2.  **Cost Matrix Construction**: We build a similarity matrix between Layer $L$ of Model A and Layer $L$ of Model B.
    *   *Metric*: Pearson correlation of activation vectors.
3.  **Optimal Transport**: We solve the **Linear Sum Assignment Problem (LSAP)** using the **Hungarian Algorithm** (or the faster **Sinkhorn-Knopp** algorithm for large layers) to find the optimal permutation $P$ that aligns Model B's neurons to Model A.
4.  **Re-Basin**: We apply permutation $P$ to Model B's weights: $W'_B = P^T W_B P$.

### 3. The "Conflict" (Fisher Information)
Once aligned, we can't just average the weights ($W_{merged} = 0.5W_A + 0.5W_B$). This destroys information.

**Algorithm: Fisher-Weighted Averaging**
We use the **Fisher Information Matrix ($F$)**, which estimates how "important" each parameter is to the model's loss.
$$ W_{merged} = \frac{F_A W_A + F_B W_B}{F_A + F_B} $$
*   If Model A thinks weight $w_i$ is critical (high $F_A$) and Model B thinks it's irrelevant (low $F_B$), Model A wins.
*   If both think it's critical but disagree on the value, NeuroGit flags a **Merge Conflict**.

## 🚀 Quick Start (Hypothetical)

```bash
# 1. Initialize a repo around a base model
$ neurogit init --base llama-3-8b

# 2. Create a branch for a new skill
$ neurogit checkout -b skills/coding

# 3. Train your model (standard PyTorch loop)
$ python train.py --dataset python-code

# 4. Commit the new skill (saves only the delta)
$ neurogit commit -m "Trained on 1B tokens of Python"

# 5. Merge with another branch
$ neurogit checkout main
$ neurogit merge skills/coding
> Aligning layers... Done (0.4s)
> Calculating Fisher weights... Done (1.2s)
> Merge successful!
```
