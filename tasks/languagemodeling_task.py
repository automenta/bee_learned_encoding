import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import math
from skopt.space import Real, Integer, Categorical

from .base_task import Task
from data_loaders import get_ptb_data, get_batch
from models import LearnedEncodingModel
from experiment_runner import (
    train_language_model,
    evaluate_language_model,
    DEVICE,
    RANDOM_SEEDS
)

class LanguageModelingTask(Task):
    """Task for language modeling experiments."""
    def __init__(self):
        super().__init__("Language Modeling")
        self.cache = {}

    def display_options(self):
        """Display options for language modeling."""
        st.sidebar.info("This task uses the Penn Treebank dataset.")

        st.sidebar.markdown("---")
        st.sidebar.subheader("Hyperparameters")
        learning_rate = st.sidebar.number_input("Learning Rate", min_value=1e-6, max_value=1e-1, value=1e-3, format="%.e", key="lm_lr")
        embedding_dim = st.sidebar.select_slider("Embedding Dimensions", options=[50, 100, 200, 256], value=200, key="lm_emb")
        hidden_dim = st.sidebar.select_slider("Hidden Dimensions", options=[128, 200, 256, 512], value=200, key="lm_hidden")
        nlayers = st.sidebar.select_slider("Number of Transformer Layers", options=[1, 2, 3, 4], value=2, key="lm_layers")
        nhead = st.sidebar.select_slider("Number of Transformer Heads", options=[1, 2, 4, 8], value=2, key="lm_heads")
        dropout = st.sidebar.slider("Dropout Rate", min_value=0.0, max_value=0.9, value=0.2, step=0.1, key="lm_dropout")
        epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=100, value=10, key="lm_epochs")
        batch_size = st.sidebar.number_input("Batch Size", min_value=1, max_value=128, value=20, key="lm_bs")
        bptt = st.sidebar.number_input("BPTT", min_value=10, max_value=100, value=35, key="lm_bptt")

        return {
            "learning_rate": learning_rate,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "nlayers": nlayers,
            "nhead": nhead,
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "bptt": bptt
        }

    def get_search_space(self):
        """Returns the search space for the Scientist to explore."""
        return [
            Real(1e-4, 1e-2, "log-uniform", name='learning_rate'),
            Integer(50, 256, name='embedding_dim'),
            Integer(128, 512, name='hidden_dim'),
            Integer(1, 4, name='nlayers'),
            Categorical([1, 2, 4, 8], name='nhead'),
            Real(0.1, 0.5, name='dropout'),
        ]

    def _get_data(self, batch_size):
        """Internal method to cache and retrieve data."""
        cache_key = f"ptb_{batch_size}"
        if cache_key not in self.cache:
            st.info("Loading Penn Treebank dataset for the first time...")
            self.cache[cache_key] = get_ptb_data(batch_size=batch_size, device=DEVICE)
            st.success("Dataset loaded and cached.")
        return self.cache[cache_key]

    def run_experiment(self, config):
        """Run the language modeling experiment."""
        results_list = []
        history = []

        # Set defaults for params that might not be in the scientist config
        batch_size = config.get('batch_size', 20)
        bptt = config.get('bptt', 35)
        epochs = config.get('epochs', 10)

        train_data, val_data, test_data, vocab = self._get_data(batch_size)
        vocab_size = len(vocab)

        torch.manual_seed(RANDOM_SEEDS[0])
        model = LearnedEncodingModel(
            vocab_size,
            config['embedding_dim'],
            config['nhead'],
            config['nlayers'],
            config['hidden_dim'],
            config['dropout']
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        st.write("Training Language Model...")
        progress_placeholder = st.empty()
        progress_placeholder.progress(0)

        for epoch in range(epochs):
            train_loss = train_language_model(model, train_data, bptt, criterion, optimizer, epoch, epochs, progress_placeholder)
            val_loss = evaluate_language_model(model, val_data, bptt, criterion)
            val_ppl = math.exp(val_loss) if val_loss < 100 else float('inf')
            st.write(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.2f} | Val Loss: {val_loss:.2f} | Val PPL: {val_ppl:.2f}")
            history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "val_ppl": val_ppl})

        test_loss = evaluate_language_model(model, test_data, bptt, criterion)
        test_ppl = math.exp(test_loss) if test_loss < 100 else float('inf')

        st.success(f"Training complete.")
        st.write(f"**Test Loss:** {test_loss:.2f}")
        st.write(f"**Test Perplexity:** {test_ppl:.2f}")

        results_list.append({
            "Model": "Learned Encoding",
            "Test Loss": test_loss,
            "Test Perplexity": test_ppl,
            "Parameters": sum(p.numel() for p in model.parameters())
        })

        results_df = pd.DataFrame(results_list)

        return {
            "type": "language-modeling",
            "results_df": results_df,
            "history": pd.DataFrame(history)
        }
