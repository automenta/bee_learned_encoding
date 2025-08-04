import streamlit as st
import torch
import pandas as pd
from tasks import Task
from data_loaders import get_squad_data
from transformers import BertForQuestionAnswering, BertTokenizerFast, AdamW
from experiment_runner import DEVICE

class QuestionAnsweringTask(Task):
    def __init__(self):
        super().__init__("Question Answering (BERT)")

    def display_options(self):
        st.sidebar.info("A BERT-based model for extractive question answering on the SQuAD dataset.")
        learning_rate = st.sidebar.number_input("Learning Rate", value=2e-5, format="%.e")
        epochs = st.sidebar.number_input("Epochs", value=1)
        return {"learning_rate": learning_rate, "epochs": epochs}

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
