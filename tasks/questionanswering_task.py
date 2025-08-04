import streamlit as st
import torch
import torch.optim as optim
import pandas as pd
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from skopt.space import Real, Integer, Categorical

from .base_task import Task
from data_loaders import get_squad_data
from experiment_runner import (
    train_qa_model,
    evaluate_qa_model,
    DEVICE,
    RANDOM_SEEDS
)

class QuestionAnsweringTask(Task):
    """Task for Question Answering experiments."""
    def __init__(self):
        super().__init__("Question Answering")
        self.cache = {}

    def display_options(self):
        """Display options for Question Answering."""
        st.sidebar.info("This task fine-tunes a transformer model on the SQuAD dataset.")

        st.sidebar.markdown("---")
        st.sidebar.subheader("Hyperparameters")
        model_name = st.sidebar.selectbox("Select Transformer Model", ["distilbert-base-uncased", "bert-base-uncased"], key="qa_model")
        learning_rate = st.sidebar.number_input("Learning Rate", min_value=1e-6, max_value=1e-3, value=2e-5, format="%.e", key="qa_lr")
        epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=10, value=1, key="qa_epochs")
        batch_size = st.sidebar.select_slider("Batch Size", options=[4, 8, 16, 32], value=16, key="qa_bs")

        return {
            "model_name": model_name,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
        }

    def get_search_space(self):
        """Returns the search space for the Scientist to explore."""
        # For QA, we typically tune learning rate and batch size for a given model.
        # The model itself is a categorical choice.
        return [
            Categorical(["distilbert-base-uncased", "bert-base-uncased"], name='model_name'),
            Real(1e-6, 5e-5, "log-uniform", name='learning_rate'),
            Categorical([8, 16, 32], name='batch_size')
        ]

    def _get_data(self, tokenizer, batch_size):
        """Cache for SQuAD data."""
        # Data depends on tokenizer and batch size
        cache_key = f"squad_{tokenizer.name_or_path}_{batch_size}"
        if cache_key not in self.cache:
            st.info(f"Loading and tokenizing SQuAD for {tokenizer.name_or_path}...")
            self.cache[cache_key] = get_squad_data(tokenizer, batch_size)
            st.success("SQuAD data loaded and cached.")
        return self.cache[cache_key]

    def _get_model_and_tokenizer(self, model_name):
        """Cache for models and tokenizers."""
        if model_name not in self.cache:
            st.info(f"Loading tokenizer and model for '{model_name}'...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(DEVICE)
            self.cache[model_name] = (tokenizer, model)
            st.success(f"'{model_name}' loaded and cached.")
        return self.cache[model_name]

    def run_experiment(self, config):
        """Run the Question Answering experiment."""
        results_list = []
        history = []
        model_name = config['model_name']
        epochs = config.get('epochs', 1) # Default epochs
        batch_size = config.get('batch_size', 16) # Default batch size

        tokenizer, model = self._get_model_and_tokenizer(model_name)
        train_loader, val_loader, raw_val_dataset = self._get_data(tokenizer, batch_size)

        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])

        st.write(f"Fine-tuning '{model_name}' on SQuAD...")
        for epoch in range(epochs):
            st.write(f"--- Epoch {epoch + 1}/{epochs} ---")
            progress_bar = st.progress(0)
            train_qa_model(model, train_loader, optimizer, progress_bar)

            st.write("Evaluating on validation set...")
            em_score, f1_score = evaluate_qa_model(model, tokenizer, val_loader, raw_val_dataset)
            st.write(f"Validation EM: {em_score:.4f} | Validation F1: {f1_score:.4f}")
            history.append({"epoch": epoch + 1, "em_score": em_score, "f1_score": f1_score})

        st.success("Fine-tuning complete.")

        final_em = history[-1]['em_score'] if history else 0
        final_f1 = history[-1]['f1_score'] if history else 0

        results_list.append({
            "Model": model_name,
            "Epochs": epochs,
            "Exact Match": final_em,
            "F1 Score": final_f1,
            "Parameters": sum(p.numel() for p in model.parameters())
        })

        results_df = pd.DataFrame(results_list)

        return {
            "type": "question-answering",
            "results_df": results_df,
            "history": pd.DataFrame(history) if history else pd.DataFrame()
        }
