# Character-Level Language Models and Word Embeddings from Scratch

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/NLTK-154F5B" alt="NLTK">
  <img src="https://img.shields.io/badge/Matplotlib-11557C" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

Language modelling built up from first principles in PyTorch: a count-based bigram model, the same model trained as a neural network, and Word2Vec-style word embeddings with clustering and visualisation.

## What is inside

The whole project is in `NLP.ipynb`. `NLP.py` is a script export of the same notebook.

### 1. Count-based bigram model

- Dataset: `names.txt`, 32,033 English first names (2 to 15 characters). The vocabulary is 26 letters plus a `.` token that marks the start and end of a name.
- A 27x27 bigram count table, visualised as a heat map and turned into next-character probabilities (with add-one smoothing).
- Sampling new names from the model and scoring words by average negative log-likelihood: real names score about 2.4 per character, uniformly random strings about 5.1.

### 2. Neural bigram model

- 228,146 training bigrams with one-hot encoded inputs and a single 27x27 linear layer followed by softmax.
- Forward pass, negative log-likelihood loss, backpropagation and gradient-descent updates written out explicitly. The loss converges to about 2.51, close to the count-based model.
- Sampling new names from the trained network.

### 3. Word embeddings (CBOW-style model)

- A PyTorch model with an embedding layer, a 128-unit ReLU hidden layer and log-softmax output that predicts a word from the preceding context words. Trained with SGD and NLL loss.
- Trained on an English article (3-word context, 10-dimensional embeddings) and on a short Polish text (2-word context).
- Embeddings exported to `embeddings.npy`, grouped with **k-means** (5 clusters) and visualised in 2D with **t-SNE** and convex hulls.

## How to run

```bash
pip install torch numpy matplotlib scikit-learn scipy nltk wget
jupyter notebook NLP.ipynb
```

The notebook downloads its text data from URLs. A copy of the names dataset is included as `names.txt`.

## Acknowledgements

- The bigram part follows Andrej Karpathy's *makemore* lecture.
- The CBOW model is based on code by Srijith Rajamohan, adapted from Robert Guthrie's PyTorch word-embeddings tutorial.
