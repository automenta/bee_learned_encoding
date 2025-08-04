import textwrap

class Scaffolder:
    """
    Generates the Python code for a new Task class based on a paradigm
    description from the Scout.
    """
    def generate_task_code(self, paradigm):
        """
        Takes a paradigm dictionary and returns a string of Python code
        for a new Task subclass.
        """
        task_type = paradigm['task_type']
        if task_type == "LanguageModeling":
            return self._generate_lm_task_code(paradigm)
        elif task_type == "QuestionAnswering":
            return self._generate_qa_task_code(paradigm)
        else:
            raise ValueError(f"Unknown task type: {task_type}")

    def _generate_lm_task_code(self, paradigm):
        code = f"""
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import math
from tasks import Task
from data_loaders import get_ptb_data, get_batch
from models import LearnedEncodingModel
from experiment_runner import DEVICE, RANDOM_SEEDS, train_language_model, evaluate_language_model

class LanguageModelingTask(Task):
    def __init__(self):
        super().__init__("{paradigm['name']}")

    def display_options(self):
        st.sidebar.info("{paradigm['description']}")
        learning_rate = st.sidebar.number_input("Learning Rate", value=1e-3, format="%.e")
        epochs = st.sidebar.number_input("Epochs", value=5)
        nhead = st.sidebar.select_slider("Transformer Heads", options=[2, 4, 8], value=2)
        nlayers = st.sidebar.select_slider("Transformer Layers", options=[2, 4, 6, 8], value=2)
        nhid = st.sidebar.select_slider("Transformer Hidden Dim", options=[256, 512, 1024], value=256)
        dropout = st.sidebar.slider("Dropout Rate", min_value=0.0, max_value=0.9, value=0.2, step=0.1)
        return {{
            "learning_rate": learning_rate, "epochs": epochs, "nhead": nhead,
            "nlayers": nlayers, "nhid": nhid, "dropout": dropout
        }}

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
        results_list = []
        for epoch in range(1, config['epochs'] + 1):
            st.write(f"--- Epoch {epoch} ---")
            train_loss = train_language_model(model, train_data, bptt, criterion, optimizer, epoch - 1, config['epochs'], progress_placeholder)
            st.write(f"Train Loss: {train_loss:.4f}")

            val_loss = evaluate_language_model(model, val_data, bptt, criterion)
            val_perplexity = math.exp(val_loss)
            st.write(f"Validation Perplexity: {val_perplexity:.2f}")
            results_list.append({{'Epoch': epoch, 'Validation Perplexity': val_perplexity}})

        st.success("Training complete. Evaluating on test set...")
        test_loss = evaluate_language_model(model, test_data, bptt, criterion)
        test_perplexity = math.exp(test_loss)

        st.write(f"**Test Perplexity:** {test_perplexity:.2f}")

        # Display epoch-by-epoch results
        st.line_chart(pd.DataFrame(results_list).rename(columns={'Epoch':'index'}).set_index('index'))

        results_df = pd.DataFrame([{{'Model': 'Learned Encoding LM', 'Final Test Perplexity': test_perplexity}}])
        st.dataframe(results_df)
"""
        return textwrap.dedent(code)

    def _generate_qa_task_code(self, paradigm):
        code = f"""
import streamlit as st
import torch
import pandas as pd
from tasks import Task
from data_loaders import get_squad_data
from transformers import BertForQuestionAnswering, BertTokenizerFast, AdamW
from experiment_runner import DEVICE
from experiment_runner import DEVICE, train_qa_model, evaluate_qa_model

class QuestionAnsweringTask(Task):
    def __init__(self):
        super().__init__("{paradigm['name']}")

    def display_options(self):
        st.sidebar.info("{paradigm['description']}")
        learning_rate = st.sidebar.number_input("Learning Rate", value=2e-5, format="%.e")
        epochs = st.sidebar.number_input("Epochs", value=1, max_value=5)
        return {{"learning_rate": learning_rate, "epochs": epochs}}

    def run_experiment(self, config):
        st.info("Loading SQuAD dataset and pre-trained BERT model...")
        tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
        train_loader, val_loader, val_dataset_raw = get_squad_data(tokenizer, batch_size=16)
        model = BertForQuestionAnswering.from_pretrained('bert-base-uncased').to(DEVICE)
        st.success("Dataset and model loaded.")

        optimizer = AdamW(model.parameters(), lr=config['learning_rate'])

        for epoch in range(1, config['epochs'] + 1):
            st.write(f"--- Epoch {epoch} ---")
            progress_bar = st.progress(0)
            train_qa_model(model, train_loader, optimizer, progress_bar)

        st.success("Training complete. Starting evaluation...")

        avg_em, avg_f1 = evaluate_qa_model(model, tokenizer, val_loader, val_dataset_raw)

        st.header("Evaluation Results")
        col1, col2 = st.columns(2)
        col1.metric("Exact Match (EM)", f"{{avg_em:.2%}}")
        col2.metric("F1 Score", f"{{avg_f1:.2%}}")

        results_df = pd.DataFrame([{{'Exact Match': avg_em, 'F1 Score': avg_f1}}])
        st.dataframe(results_df)
"""
        return textwrap.dedent(code)
