import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import random

def generate_tsne_visualization(embedding_matrix, vocab, filename="tsne.png", num_words_to_plot=100):
    """
    Generates and saves a t-SNE visualization of the embedding matrix.
    """
    print(f"Generating t-SNE visualization for {len(vocab)} words...")

    # Ensure we don't plot more words than exist in the vocab
    num_words_to_plot = min(num_words_to_plot, len(vocab))

    # Select a random subset of words to plot to avoid clutter
    indices_to_plot = random.sample(range(len(vocab)), num_words_to_plot)
    embeddings_to_plot = embedding_matrix[indices_to_plot, :]
    words_to_plot = [vocab.idx2word[i] for i in indices_to_plot]

    tsne = TSNE(n_components=2, perplexity=15, random_state=42, init='random', learning_rate=200)

    # Get the 2D coordinates
    coords = tsne.fit_transform(embeddings_to_plot)

    # Plot
    plt.figure(figsize=(15, 15))
    plt.scatter(coords[:, 0], coords[:, 1])

    for i, word in enumerate(words_to_plot):
        plt.annotate(word, (coords[i, 0], coords[i, 1]))

    plt.title("t-SNE Visualization of Word Embeddings")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")

    plt.savefig(filename)
    print(f"t-SNE plot saved to {filename}")
    plt.close()
