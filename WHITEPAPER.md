# NeuroGit: A Protocol for Semantic Versioning and Merging of Neural Networks

**Abstract**
The development of artificial intelligence is currently hindered by the monolithic nature of neural network weights. Unlike software, where code can be modularized, branched, and merged, AI models are treated as opaque binary blobs. This paper introduces **NeuroGit**, a distributed version control system for deep learning models. By implementing a **Canonical Alignment Protocol (CAP)** to resolve permutation invariance and utilizing **Gradient Delta Patching**, NeuroGit enables the semantic merging of disjoint training runs. This allows developers to combine "skills" from different models (e.g., a French language module and a Python coding module) into a single architecture without retraining, effectively democratizing the composition of intelligence.

## 1. Introduction

### 1.1 The "Binary Blob" Crisis
In modern software engineering, the ability to collaborate is underpinned by Version Control Systems (VCS) like Git. Developers can work on separate features in parallel branches and merge them seamlessly.

In contrast, AI development is stuck in a pre-VCS era. If Team A fine-tunes a model on medical data and Team B fine-tunes the same base model on legal data, there is no standard way to combine their work. The weights have diverged, and simple averaging destroys performance due to the non-linear and permutation-invariant nature of neural networks. The only current solution is to curate a combined dataset and retrain from scratch—a process that is prohibitively expensive and wasteful.

### 1.2 The Thesis: Composable Intelligence
We propose that intelligence should be composable. A neural network should not be a static artifact but a dynamic collection of skills that can be versioned, diffed, and patched. **NeuroGit** provides the mathematical and protocol layer to make this possible.

## 2. System Architecture

NeuroGit operates on three novel mechanisms: The Canonical Alignment Protocol, Semantic Diffing, and the Merge Engine.

### 2.1 The Canonical Alignment Protocol (CAP)
Neural networks exhibit **permutation invariance**: the hidden units in a layer can be permuted (swapped) without changing the function computed by the network, provided the incoming and outgoing weights are permuted correspondingly. This means two models trained on the same data might have identical behavior but completely different weight matrices, making simple subtraction or averaging impossible.

**The Solution**: CAP defines a deterministic "canonical form" for any neural network.
1.  **Activation Matching**: Before any operation, NeuroGit runs a calibration dataset through the model.
2.  **Sorting**: Neurons in each layer are sorted based on their activation statistics (e.g., mean activation magnitude) or by matching them to a "Base Model" using the Hungarian Algorithm for optimal assignment.
3.  **Realignment**: The weights are permuted to match this canonical order. Once aligned, two models share a common "semantic coordinate system."

### 2.2 Semantic Diffing (The "Delta")
In Git, a "diff" is a change in text lines. In NeuroGit, a "diff" is a **Low-Rank Gradient Update**.

Instead of storing the full weight matrix for every version, NeuroGit treats a "commit" as a low-rank decomposition (matrices $A$ and $B$ such that $\Delta W = A \times B$) of the change in weights. This is inspired by techniques like LoRA (Low-Rank Adaptation).
*   **Storage Efficiency**: A 70B parameter model update might only require storing a few megabytes of low-rank matrices.
*   **Composability**: These low-rank adapters represent isolated "skills" or "knowledge patches."

### 2.3 The Merge Engine
The core utility of NeuroGit is `neurogit merge`. When merging Branch A (Medical) and Branch B (Legal) into a Base Model:

1.  **Alignment**: Both branches are aligned to the Base Model using CAP.
2.  **Task Arithmetic**: We calculate the task vectors $\tau_A = W_A - W_{base}$ and $\tau_B = W_B - W_{base}$.
3.  **Fisher-Weighted Merging**: Simply adding $\tau_A + \tau_B$ can be destructive. NeuroGit uses the **Fisher Information Matrix** (an approximation of the Hessian) to determine which weights are critical for each task.
    *   If a weight $w_i$ is crucial for Medical (high Fisher score) but irrelevant for Legal, the merged weight preserves the Medical value.
    *   If a weight is crucial for both but divergent, a conflict is raised, requiring "manual resolution" (e.g., preference optimization or further fine-tuning).

## 3. The NeuroGit CLI

The user experience mirrors standard Git:

```bash
$ neurogit init
Initialized empty NeuroGit repository in /models/llama-3-8b

$ neurogit branch feature/french-translation
$ neurogit checkout feature/french-translation
# ... (Run training/fine-tuning job) ...

$ neurogit commit -m "Added French language support via LoRA"
[feature/french-translation a1b2c3d] Added French language support

$ neurogit checkout main
$ neurogit merge feature/french-translation
Auto-aligning weights... Done.
Calculating Fisher Information... Done.
Merge successful.
```

## 5. Feasibility & Prior Art

The core claims of NeuroGit are supported by recent breakthroughs in deep learning theory:

*   **Permutation Invariance**: Ainsworth et al. (2022) demonstrated in *"Git Re-Basin"* that disjoint models can be permuted into a shared "loss basin," making linear interpolation (merging) possible without retraining.
*   **Task Arithmetic**: Ilharco et al. (2022) showed that "Task Vectors" (weight deltas) can be added and subtracted to steer model behavior, proving that "skills" are additive in weight space.
*   **LoRA Composability**: The open-source community has already demonstrated that Low-Rank Adapters can be merged, though often with manual tuning. NeuroGit automates this via the Fisher-Weighted protocol.

## 6. Claims (Novelty)

1.  **System for Semantic Versioning of Neural Weights**: A method for tracking changes in neural networks not as binary blobs but as semantic, commutative weight updates.
2.  **Canonical Alignment Protocol (CAP)**: A deterministic algorithm for reordering neurons to a canonical form to enable cross-model comparison.
3.  **Fisher-Weighted Merge Engine**: A conflict-resolution mechanism for merging neural networks that uses second-order gradient information to preserve critical task performance.

## 7. Future Work
*   **Decentralized Training**: Enabling a "BitTorrent for Gradients" where thousands of peers contribute micro-updates to a global model.
*   **Conflict Resolution UI**: A visual tool for inspecting "neuron clashes" when two branches modify the same critical weights.

## 8. Conclusion
NeuroGit transforms the AI development lifecycle. By enabling the modular composition of neural networks, it reduces the need for redundant training, lowers energy consumption, and fosters a collaborative open-source ecosystem for "skills" rather than just "models."

