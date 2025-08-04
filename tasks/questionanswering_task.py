import streamlit as st
import torch
import torch.optim as optim
import pandas as pd
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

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
        super().__init__("QuestionAnswering")
        self.name = "Question Answering"

    def display_options(self):
        """Display options for Question Answering."""
        st.sidebar.info("This task fine-tunes a transformer model on the SQuAD dataset.")
        model_name = st.sidebar.selectbox("Select Transformer Model", ["distilbert-base-uncased", "bert-base-uncased"])
        learning_rate = st.sidebar.number_input("Learning Rate", min_value=1e-6, max_value=1e-3, value=2e-5, format="%.e")
        epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=10, value=1)
        batch_size = st.sidebar.select_slider("Batch Size", options=[4, 8, 16, 32], value=16)

        return {
            "model_name": model_name,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
        }

    def run_experiment(self, config):
        """Run the Question Answering experiment."""
        results_list = []
        model_name = config['model_name']

        st.info(f"Loading tokenizer and model for '{model_name}'...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(DEVICE)
        st.success("Tokenizer and model loaded.")

        st.info("Loading SQuAD dataset...")
        train_loader, val_loader, raw_val_dataset = get_squad_data(tokenizer, batch_size=config['batch_size'])
        st.success("Dataset loaded.")

        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])

        st.write(f"Fine-tuning '{model_name}' on SQuAD...")
        for epoch in range(config['epochs']):
            st.write(f"--- Epoch {epoch + 1}/{config['epochs']} ---")
            progress_bar = st.progress(0)
            train_qa_model(model, train_loader, optimizer, progress_bar)

            st.write("Evaluating on validation set...")
            em_score, f1_score = evaluate_qa_model(model, tokenizer, val_loader, raw_val_dataset)
            st.write(f"Validation EM: {em_score:.4f} | Validation F1: {f1_score:.4f}")

        st.success("Fine-tuning complete.")

        results_list.append({
            "Model": model_name,
            "Epochs": config['epochs'],
            "Exact Match": em_score,
            "F1 Score": f1_score,
            "Parameters": sum(p.numel() for p in model.parameters())
        })

        results_df = pd.DataFrame(results_list)
        st.dataframe(results_df)
