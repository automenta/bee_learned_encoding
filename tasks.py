import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.decomposition import PCA
import math
import numpy as np

from data_loaders import get_classification_data
from models import (
    LearnedEncodingClassificationModel,
    FullEmbeddingClassificationModel,
    PrecompressedClassificationModel,
    Autoencoder
)
from experiment_runner import (
    train_classifier,
    evaluate_classifier,
    generate_tsne_visualization,
    DEVICE,
    RANDOM_SEEDS,
    FULL_EMBEDDING_DIM
)

class Task:
    """Abstract base class for a research task."""
    def __init__(self, name):
        self.name = name

    def display_options(self):
        """Display task-specific options in the Streamlit sidebar."""
        raise NotImplementedError

    def run_experiment(self, config):
        """Run the experiment for this task."""
        raise NotImplementedError

class ClassificationTask(Task):
    """Task for text classification experiments."""
    def __init__(self):
        super().__init__("Classification")

    def display_options(self):
        """Display options for classification."""
        dataset = st.sidebar.selectbox("Select Dataset", ["IMDB", "AG_NEWS"])

        available_models = [
            "Full Embedding",
            "Learned Encoding",
            "Autoencoder Baseline",
            "PCA Baseline",
            "Random Baseline"
        ]
        selected_models = st.sidebar.multiselect("Select Models to Compare", available_models, default=["Full Embedding", "Learned Encoding"])

        learning_rate = st.sidebar.number_input("Learning Rate", min_value=1e-6, max_value=1e-1, value=1e-3, format="%.e")
        hidden_dim = st.sidebar.select_slider("Hidden Dimensions", options=[64, 128, 256, 512], value=128)
        dropout = st.sidebar.slider("Dropout Rate", min_value=0.0, max_value=0.9, value=0.5, step=0.1)
        epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=100, value=5)

        compression_ratios_str = st.sidebar.text_input("Compression Ratios (comma-separated)", "2, 4, 8")
        try:
            compression_ratios = [int(r.strip()) for r in compression_ratios_str.split(',')]
        except ValueError:
            st.sidebar.error("Please enter a valid comma-separated list of integers.")
            compression_ratios = []

        return {
            "dataset": dataset,
            "models": selected_models,
            "learning_rate": learning_rate,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "epochs": epochs,
            "compression_ratios": compression_ratios
        }

    def run_experiment(self, config):
        """Run the classification experiment."""
        results_list = []
        trained_models = {}

        st.info(f"Loading {config['dataset']} dataset...")
        train_loader, val_loader, test_loader, vocab, num_classes = get_classification_data(
            config['dataset'].lower(), batch_size=32, device=DEVICE
        )
        vocab_size = len(vocab)
        st.success("Dataset loaded successfully.")

        criterion = nn.BCEWithLogitsLoss() if num_classes == 2 else nn.CrossEntropyLoss()

        if "Full Embedding" in config['models']:
            with st.expander("Training Full Embedding Model", expanded=True):
                st.write("Running...")
                progress_placeholder = st.empty()
                progress_placeholder.progress(0)

                torch.manual_seed(RANDOM_SEEDS[0])
                model = FullEmbeddingClassificationModel(vocab_size, FULL_EMBEDDING_DIM, config['hidden_dim'], num_classes, config['dropout']).to(DEVICE)
                optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

                for epoch in range(config['epochs']):
                    train_classifier(model, train_loader, optimizer, criterion, epoch, config['epochs'], progress_placeholder)

                test_loss, test_acc = evaluate_classifier(model, test_loader, criterion)

                st.write(f"**Test Accuracy:** {test_acc:.4f}")
                results_list.append({"Model": "Full Embedding", "Accuracy": test_acc, "Parameters": sum(p.numel() for p in model.parameters())})
                trained_models["Full Embedding"] = model

                with st.spinner("Generating t-SNE plot..."):
                    embedding_matrix = model.get_embedding_matrix().cpu()
                    fig = generate_tsne_visualization(embedding_matrix, vocab)
                    st.pyplot(fig)

        if "Learned Encoding" in config['models']:
            for ratio in config['compression_ratios']:
                model_name = f"Learned Encoding {ratio}:1"
                with st.expander(f"Training {model_name} Model", expanded=True):
                    st.write("Running...")
                    progress_placeholder = st.empty()
                    progress_placeholder.progress(0)

                    compressed_dim = FULL_EMBEDDING_DIM // ratio

                    torch.manual_seed(RANDOM_SEEDS[0])
                    model = LearnedEncodingClassificationModel(vocab_size, compressed_dim, config['hidden_dim'], num_classes, config['dropout']).to(DEVICE)
                    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

                    for epoch in range(config['epochs']):
                        train_classifier(model, train_loader, optimizer, criterion, epoch, config['epochs'], progress_placeholder)

                    test_loss, test_acc = evaluate_classifier(model, test_loader, criterion)

                    st.write(f"**Test Accuracy:** {test_acc:.4f}")
                    results_list.append({"Model": model_name, "Accuracy": test_acc, "Parameters": sum(p.numel() for p in model.parameters())})
                    trained_models[model_name] = model

                    with st.spinner("Generating t-SNE plot..."):
                        embedding_matrix = model.get_embedding_matrix().cpu()
                        fig = generate_tsne_visualization(embedding_matrix, vocab)
                        st.pyplot(fig)

        if any(m in config['models'] for m in ["PCA Baseline", "Random Baseline", "Autoencoder Baseline"]):
            if "Full Embedding" not in trained_models:
                st.error("The 'Full Embedding' model must be run to create the baseline embeddings for PCA, Random, and Autoencoder models.")
            else:
                full_embedding_tensor = trained_models["Full Embedding"].get_embedding_matrix().cpu()
                full_embedding_matrix = full_embedding_tensor.numpy()

                # --- Function to run baseline experiments ---
                def run_baseline(model_name_prefix, compressed_embeddings, ratio):
                    model_name = f"{model_name_prefix} {ratio}:1"
                    with st.expander(f"Training {model_name} Model", expanded=True):
                        st.write("Running...")
                        progress_placeholder = st.empty()
                        progress_placeholder.progress(0)

                        torch.manual_seed(RANDOM_SEEDS[0])
                        model = PrecompressedClassificationModel(
                            torch.tensor(compressed_embeddings, dtype=torch.float).to(DEVICE),
                            config['hidden_dim'],
                            num_classes,
                            config['dropout']
                        ).to(DEVICE)
                        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

                        for epoch in range(config['epochs']):
                            train_classifier(model, train_loader, optimizer, criterion, epoch, config['epochs'], progress_placeholder)

                        test_loss, test_acc = evaluate_classifier(model, test_loader, criterion)

                        st.write(f"**Test Accuracy:** {test_acc:.4f}")
                        results_list.append({"Model": model_name, "Accuracy": test_acc, "Parameters": sum(p.numel() for p in model.parameters())})
                        trained_models[model_name] = model

                        with st.spinner("Generating t-SNE plot..."):
                            embedding_matrix = model.get_embedding_matrix().cpu()
                            fig = generate_tsne_visualization(embedding_matrix, vocab)
                            st.pyplot(fig)

                # --- PCA Baseline ---
                if "PCA Baseline" in config['models']:
                    for ratio in config['compression_ratios']:
                        compressed_dim = FULL_EMBEDDING_DIM // ratio
                        pca = PCA(n_components=compressed_dim)
                        compressed_embeddings = pca.fit_transform(full_embedding_matrix)
                        run_baseline("PCA Baseline", compressed_embeddings, ratio)

                # --- Random Baseline ---
                if "Random Baseline" in config['models']:
                    for ratio in config['compression_ratios']:
                        compressed_dim = FULL_EMBEDDING_DIM // ratio
                        projection_matrix = np.random.randn(FULL_EMBEDDING_DIM, compressed_dim)
                        compressed_embeddings = full_embedding_matrix @ projection_matrix
                        run_baseline("Random Baseline", compressed_embeddings, ratio)

                # --- Autoencoder Baseline ---
                if "Autoencoder Baseline" in config['models']:
                    for ratio in config['compression_ratios']:
                        compressed_dim = FULL_EMBEDDING_DIM // ratio
                        model_name = f"Autoencoder Baseline {ratio}:1"
                        with st.expander(f"Training Autoencoder for {model_name}", expanded=True):
                            ae = Autoencoder(original_dim=FULL_EMBEDDING_DIM, compressed_dim=compressed_dim).to(DEVICE)
                            ae_optimizer = optim.Adam(ae.parameters(), lr=1e-3)
                            ae_criterion = nn.MSELoss()

                            st.write("Training Autoencoder...")
                            ae_progress = st.progress(0)
                            for epoch in range(50): # Train autoencoder for 50 epochs
                                ae_optimizer.zero_grad()
                                outputs = ae(full_embedding_tensor.to(DEVICE))
                                loss = ae_criterion(outputs, full_embedding_tensor.to(DEVICE))
                                loss.backward()
                                ae_optimizer.step()
                                if (epoch + 1) % 5 == 0:
                                    st.write(f"Epoch {epoch+1}, AE Loss: {loss.item():.6f}")
                                ae_progress.progress((epoch + 1) / 50)

                            compressed_embeddings = ae.encoder(full_embedding_tensor.to(DEVICE)).detach().cpu().numpy()

                        run_baseline("Autoencoder Baseline", compressed_embeddings, ratio)

        results_df = pd.DataFrame(results_list) if results_list else pd.DataFrame()
        st.dataframe(results_df)
