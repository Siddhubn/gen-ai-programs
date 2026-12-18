# Word Embedding Experiments

**More Clarity at :** https://siddhubn.github.io/gen-ai-programs/

Two Python exercises using pretrained Google News Word2Vec embeddings. One explores analogies and nearest neighbors; the other plots a chosen vocabulary as two-dimensional PCA and t-SNE projections. Neither script trains the embeddings.

## Run locally

In a Python virtual environment:

```sh
python -m pip install gensim numpy matplotlib scikit-learn
```

The first run downloads a large model, so allow for network access, disk space, and memory. Two small local edits are needed in the current examples:

- In `word_vectors,relationships.py`, correct both `most_similiar` calls to `most_similar` and change `conputer` to `computer`.
- In `pca and tsne.py`, use at least six different in-vocabulary words. The configured t-SNE perplexity of 5 must be lower than the number of samples.

```sh
python 'word_vectors,relationships.py'
python 'pca and tsne.py'
```
