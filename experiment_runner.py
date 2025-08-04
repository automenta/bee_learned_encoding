import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import random

from data_loaders import get_classification_data
from models import (
    LearnedEncodingClassificationModel,
    FullEmbeddingClassificationModel,
    PrecompressedClassificationModel,
    Autoencoder
)

# --- Constants ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEEDS = [42] # Using a single seed for reproducibility in the workstation
FULL_EMBEDDING_DIM = 256 # A standard dimension for the full embedding

def train_classifier(model, train_loader, optimizer, criterion, epoch, num_epochs, progress_placeholder):
    model.train()
    total_loss = 0.
    for i, (labels, texts) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(texts)
        if outputs.shape[1] == 1: # Binary classification
            outputs = outputs.squeeze(1)
        loss = criterion(outputs, labels.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        progress = (epoch + (i + 1) / len(train_loader)) / num_epochs
        progress_placeholder.progress(progress)

    return total_loss / len(train_loader)

def evaluate_classifier(model, val_loader, criterion):
    model.eval()
    total_loss = 0.
    all_preds, all_labels = [], []
    with torch.no_grad():
        for labels, texts in val_loader:
            outputs = model(texts)
            if outputs.shape[1] == 1: # Binary classification
                outputs = outputs.squeeze(1)
                preds = (torch.sigmoid(outputs) > 0.5).long()
            else: # Multiclass classification
                preds = torch.argmax(outputs, dim=1)

            loss = criterion(outputs, labels.float())
            total_loss += loss.item()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return total_loss / len(val_loader), accuracy

def generate_tsne_visualization(embedding_matrix, vocab, num_words_to_plot=100):
    """
    Generates and returns a t-SNE visualization of the embedding matrix.
    """
    word_list = vocab.get_itos()
    num_words_to_plot = min(num_words_to_plot, len(word_list))

    indices_to_plot = random.sample(range(len(word_list)), num_words_to_plot)
    embeddings_to_plot = embedding_matrix[indices_to_plot, :]
    words_to_plot = [word_list[i] for i in indices_to_plot]

    tsne = TSNE(n_components=2, perplexity=15, random_state=42, init='random', learning_rate=200)
    coords = tsne.fit_transform(embeddings_to_plot)

    fig, ax = plt.subplots(figsize=(15, 15))
    ax.scatter(coords[:, 0], coords[:, 1])

    for i, word in enumerate(words_to_plot):
        ax.annotate(word, (coords[i, 0], coords[i, 1]))

    ax.set_title("t-SNE Visualization of Word Embeddings")
    return fig

# This file now contains only generic, reusable functions for running experiments.
# Task-specific logic has been moved to the `tasks.py` file.
