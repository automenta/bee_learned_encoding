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
            target_labels = labels.float()
        else: # Multiclass classification
            target_labels = labels
        loss = criterion(outputs, target_labels)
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

            if outputs.shape[1] == 1:
                target_labels = labels.float()
            else:
                target_labels = labels
            loss = criterion(outputs, target_labels)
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

import math
from data_loaders import get_batch
import re
import string
from collections import Counter

# --- Language Modeling Functions ---
def train_language_model(model, train_data, bptt, criterion, optimizer, epoch, num_epochs, progress_placeholder):
    model.train()
    total_loss = 0.
    for batch, i in enumerate(range(0, train_data.size(0) - 1, bptt)):
        data, targets = get_batch(train_data, i, bptt)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output.view(-1, output.size(-1)), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        total_loss += loss.item()
        progress = (epoch + (batch * bptt) / train_data.size(0)) / num_epochs
        progress_placeholder.progress(progress)
    return total_loss / (len(train_data) - 1 / bptt)

def evaluate_language_model(model, data_source, bptt, criterion):
    model.eval()
    total_loss = 0.
    with torch.no_grad():
        for i in range(0, data_source.size(0) - 1, bptt):
            data, targets = get_batch(data_source, i, bptt)
            output = model(data)
            total_loss += len(data) * criterion(output.view(-1, output.size(-1)), targets).item()
    return total_loss / (len(data_source) - 1)


# --- Question Answering Functions ---
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\\b(a|an|the)\\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)

def train_qa_model(model, loader, optimizer, progress_bar):
    model.train()
    for i, batch in enumerate(loader):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        start_positions = batch['start_positions'].to(DEVICE)
        end_positions = batch['end_positions'].to(DEVICE)
        outputs = model(input_ids, attention_mask=attention_mask, start_positions=start_positions, end_positions=end_positions)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        progress_bar.progress((i + 1) / len(loader))

def evaluate_qa_model(model, tokenizer, val_loader, val_dataset_raw):
    model.eval()
    all_f1, all_em = [], []
    example_idx = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            outputs = model(input_ids, attention_mask=attention_mask)
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

            for i in range(input_ids.shape[0]):
                start_pred = torch.argmax(start_logits[i])
                end_pred = torch.argmax(end_logits[i])

                if end_pred >= start_pred:
                    pred_ids = input_ids[i][start_pred:end_pred+1]
                    predicted_text = tokenizer.decode(pred_ids, skip_special_tokens=True)
                else:
                    predicted_text = ""

                raw_example = val_dataset_raw[example_idx]
                ground_truths = [ans['text'] for ans in raw_example['answers']]

                em = metric_max_over_ground_truths(exact_match_score, predicted_text, ground_truths)
                f1 = metric_max_over_ground_truths(f1_score, predicted_text, ground_truths)

                all_em.append(em)
                all_f1.append(f1)
                example_idx += 1

    avg_em = sum(all_em) / len(all_em)
    avg_f1 = sum(all_f1) / len(all_f1)
    return avg_em, avg_f1
