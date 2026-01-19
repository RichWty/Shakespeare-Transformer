# 🎭 Shakespeare Style Transfer with Transformers

> A PyTorch implementation of a Decoder-Only Transformer trained from scratch to generate Shakespearean text.

## 📌 Overview
This project explores the capabilities of Generative AI by training a **Transformer model (GPT-style)** on the complete works of William Shakespeare. 

We implemented the architecture **from scratch** (Self-Attention, Positional Embeddings, LayerNorm) and conducted a comparative study between:
* **Small Baseline:** Character-level tokenization.
* **Large Model:** Subword-level (BPE) tokenization with 12 layers.

## 🏗 Architecture & Engineering
* **Model:** Decoder-Only Transformer (Custom implementation in `model.py`).
* **Tokenization:** Comparison between `CharTokenizer` (vocab: 78) and `GPT2-BPE` (vocab: 50k).
* **Data Engineering:** Solved a critical "short-context" overfitting issue by implementing a **dialogue-grouping algorithm**, forcing the model to learn long-range dependencies instead of memorizing line breaks.

## 📊 Results
We evaluated the models using BLEU, ROUGE, and Perplexity metrics, alongside qualitative human evaluation.

| Model | Tokenizer | Perplexity | ROUGE-L | Observations |
| :--- | :--- | :--- | :--- | :--- |
| Small Baseline | Char | 1.19 | 0.06 | High confidence but nonsense words. |
| **Large Tuned** | **Subword** | **2.22** | **0.08** | **Coherent structure, valid vocabulary, deep syntax.** |

*Note: The higher perplexity in the final model reflects active learning of complex probability distributions, whereas the baseline overfitted on silence/EOS tokens.*

### Generation Sample (Large Model)
> **Prompt:** "To be, or not to be, that is the"
>
> **Generated:** "question: Whether 'tis time to make the act and speed Of a full-charged nature, grief doth so In him it zeal to utterance..."

## 🚀 Usage

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Training
To train the Large Subword model:
```bash
python train.py
```
*Parameters can be adjusted in the CONFIG dictionary within the script.*

### 3. Evaluation
To generate text and compute BLEU/ROUGE scores:
```bash
python evaluate.py
```

## 📂 Project Structure
* `model.py`: Manual implementation of Multi-Head Attention and Transformer Blocks.

* `dataset.py`: Custom PyTorch Dataset with dialogue grouping logic.

* `evaluate.py`: Text generation loop with Temperature and Top-K sampling.

## 👤 Author
Richard Watry - Project for NeuralNetwork / University Polytehnica of Bucharest