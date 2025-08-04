import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import math
from tasks import Task
from data_loaders import get_ptb_data, get_batch
from models import LearnedEncodingModel
from experiment_runner import DEVICE, RANDOM_SEEDS

# --- LM Training and Evaluation Functions ---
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
        for i in range(0, data_source.size(0) - 1, bptt)):
            data, targets = get_batch(data_source, i, bptt)
            output = model(data)
            total_loss += len(data) * criterion(output.view(-1, output.size(-1)), targets).item()
    return total_loss / (len(data_source) - 1)

class LanguageModelingTask(Task):
    def __init__(self):
        super().__init__("Language Modeling (Transformer)")

    def display_options(self):
        st.sidebar.info("A Transformer-based language model trained on the Penn Treebank dataset.")
        learning_rate = st.sidebar.number_input("Learning Rate", value=1e-3, format="%.e")
        epochs = st.sidebar.number_input("Epochs", value=5)
        nhead = st.sidebar.select_slider("Transformer Heads", options=[2, 4, 8], value=2)
        nlayers = st.sidebar.select_slider("Transformer Layers", options=[2, 4, 6, 8], value=2)
        nhid = st.sidebar.select_slider("Transformer Hidden Dim", options=[256, 512, 1024], value=256)
        dropout = st.sidebar.slider("Dropout Rate", min_value=0.0, max_value=0.9, value=0.2, step=0.1)
        return {
            "learning_rate": learning_rate, "epochs": epochs, "nhead": nhead,
            "nlayers": nlayers, "nhid": nhid, "dropout": dropout
        }

    def run_experiment(self, config):
        st.info("Loading Penn Treebank (PTB) dataset...")
        train_data, val_data, test_data, vocab = get_ptb_data(batch_size=20, device=DEVICE)
        vocab_size = len(vocab)
        st.success("Dataset loaded.")

        bptt = 35
        criterion = nn.CrossEntropyLoss()

        model = LearnedEncodingModel(vocab_size, config['nhid'], config['nhead'], config['nlayers'], config['nhid'], config['dropout']).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        progress_placeholder = st.empty()
        for epoch in range(config['epochs']):
            train_language_model(model, train_data, bptt, criterion, optimizer, epoch, config['epochs'], progress_placeholder)

        test_loss = evaluate_language_model(model, test_data, bptt, criterion)
        perplexity = math.exp(test_loss)

        st.write(f"**Test Perplexity:** {perplexity:.2f}")
        results_df = pd.DataFrame([{'Model': 'Learned Encoding LM', 'Test Perplexity': perplexity}])
        st.dataframe(results_df)
