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
        for i in range(0, data_source.size(0) - 1, bptt):
            data, targets = get_batch(data_source, i, bptt)
            output = model(data)
            total_loss += len(data) * criterion(output.view(-1, output.size(-1)), targets).item()
    return total_loss / (len(data_source) - 1)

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
        for epoch in range(config['epochs']):
            train_language_model(model, train_data, bptt, criterion, optimizer, epoch, config['epochs'], progress_placeholder)

        test_loss = evaluate_language_model(model, test_data, bptt, criterion)
        perplexity = math.exp(test_loss)

        st.write(f"**Test Perplexity:** {perplexity:.2f}")
        results_df = pd.DataFrame([{{'Model': 'Learned Encoding LM', 'Test Perplexity': perplexity}}])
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

class QuestionAnsweringTask(Task):
    def __init__(self):
        super().__init__("{paradigm['name']}")

    def display_options(self):
        st.sidebar.info("{paradigm['description']}")
        learning_rate = st.sidebar.number_input("Learning Rate", value=2e-5, format="%.e")
        epochs = st.sidebar.number_input("Epochs", value=1)
        return {{"learning_rate": learning_rate, "epochs": epochs}}

    def run_experiment(self, config):
        st.info("Loading SQuAD dataset and pre-trained BERT model...")
        tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
        train_loader, val_loader = get_squad_data(tokenizer, batch_size=16)
        model = BertForQuestionAnswering.from_pretrained('bert-base-uncased').to(DEVICE)
        st.success("Dataset and model loaded.")

        optimizer = AdamW(model.parameters(), lr=config['learning_rate'])

        for epoch in range(config['epochs']):
            model.train()
            progress_bar = st.progress(0)
            for i, batch in enumerate(train_loader):
                optimizer.zero_grad()
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                start_positions = batch['start_positions'].to(DEVICE)
                end_positions = batch['end_positions'].to(DEVICE)
                outputs = model(input_ids, attention_mask=attention_mask, start_positions=start_positions, end_positions=end_positions)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                progress_bar.progress((i + 1) / len(train_loader))

        st.success("Training complete.")
        st.write("QA model evaluation is complex and not implemented in this scaffold.")
        st.info("This task demonstrates the ability to fine-tune a major pre-trained model.")
"""
        return textwrap.dedent(code)
