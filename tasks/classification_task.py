import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.decomposition import PCA
import numpy as np

from skopt.space import Real, Integer, Categorical

from .base_task import Task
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

class ClassificationTask(Task):
    """Task for text classification experiments."""
    def __init__(self):
        super().__init__("Classification")
        self.cache = {} # Simple cache for data loading

    def display_options(self):
        """Display options for classification for the manual mode."""
        dataset = st.sidebar.selectbox("Select Dataset", ["IMDB", "AG_NEWS"], key="manual_dataset")

        available_models = [
            "Full Embedding",
            "Learned Encoding",
            "Autoencoder Baseline",
            "PCA Baseline",
            "Random Baseline"
        ]
        selected_models = st.sidebar.multiselect("Select Models to Compare", available_models, default=["Full Embedding", "Learned Encoding"])

        st.sidebar.markdown("---")
        st.sidebar.subheader("Hyperparameters")
        learning_rate = st.sidebar.number_input("Learning Rate", min_value=1e-6, max_value=1e-1, value=1e-3, format="%.e", key="manual_lr")
        hidden_dim = st.sidebar.select_slider("Hidden Dimensions", options=[64, 128, 256, 512], value=128, key="manual_hidden")
        dropout = st.sidebar.slider("Dropout Rate", min_value=0.0, max_value=0.9, value=0.5, step=0.1, key="manual_dropout")
        epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=100, value=5, key="manual_epochs")

        compression_ratios_str = st.sidebar.text_input("Compression Ratios (for Learned/Baseline)", "2, 4, 8", key="manual_ratios")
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

    def get_search_space(self):
        """Returns the search space for the Scientist to explore."""
        return [
            Real(1e-5, 1e-2, "log-uniform", name='learning_rate'),
            Integer(64, 512, name='hidden_dim'),
            Real(0.1, 0.7, name='dropout'),
            Integer(2, 16, name='compression_ratio')
        ]

    def _get_data(self, dataset_name):
        """Internal method to cache and retrieve data."""
        if dataset_name not in self.cache:
            st.info(f"Loading {dataset_name} dataset for the first time...")
            self.cache[dataset_name] = get_classification_data(dataset_name.lower(), batch_size=32, device=DEVICE)
            st.success(f"{dataset_name} dataset loaded and cached.")
        return self.cache[dataset_name]

    def run_experiment(self, config):
        """
        Run the classification experiment. This method is now more modular to support
        both manual and scientist modes.
        """
        # The scientist mode will not have 'models' in its config, so we default to a single model.
        models_to_run = config.get("models", ["Learned Encoding"])

        results_list = []
        trained_models = {}

        train_loader, val_loader, test_loader, vocab, num_classes = self._get_data(config['dataset'])
        vocab_size = len(vocab)
        criterion = nn.BCEWithLogitsLoss() if num_classes == 2 else nn.CrossEntropyLoss()

        # This outer loop handles the multi-model runs from the manual UI.
        # For the scientist, it will just run once for "Learned Encoding".
        for model_type in models_to_run:
            if "Learned Encoding" in model_type:
                # Scientist can specify a single ratio, manual mode can have multiple.
                ratios = config.get("compression_ratios", [config.get("compression_ratio", 4)])
                for ratio in ratios:
                    model_name = f"Learned Encoding {ratio}:1"
                    with st.expander(f"Training {model_name} Model", expanded=True):
                        res, model = self._run_single_learned_model(config, vocab_size, num_classes, criterion, train_loader, val_loader, test_loader, ratio)
                        results_list.append(res)
                        trained_models[model_name] = model

            elif "Full Embedding" in model_type:
                 with st.expander("Training Full Embedding Model", expanded=True):
                    res, model = self._run_full_embedding_model(config, vocab_size, num_classes, criterion, train_loader, val_loader, test_loader)
                    results_list.append(res)
                    trained_models["Full Embedding"] = model

            # Baselines require the full embedding model to be trained first.
            elif any(m in model_type for m in ["PCA", "Random", "Autoencoder"]):
                if "Full Embedding" not in trained_models:
                    st.error(f"Cannot run {model_type} baseline without training the 'Full Embedding' model first.")
                    continue

                full_embedding_tensor = trained_models["Full Embedding"].get_embedding_matrix().cpu()
                ratios = config.get("compression_ratios", [4]) # Default for safety
                for ratio in ratios:
                    res, model = self._run_baseline_model(model_type, ratio, full_embedding_tensor, config, num_classes, criterion, train_loader, val_loader, test_loader)
                    results_list.append(res)
                    trained_models[res["Model"]] = model


        results_df = pd.DataFrame(results_list) if results_list else pd.DataFrame()
        return {"type": "classification", "results_df": results_df, "trained_models": trained_models, "vocab": vocab}

    def _run_single_learned_model(self, config, vocab_size, num_classes, criterion, train_loader, val_loader, test_loader, ratio):
        """Helper to run one Learned Encoding model instance."""
        model_name = f"Learned Encoding {ratio}:1"
        progress_placeholder = st.empty()
        progress_placeholder.progress(0)

        compressed_dim = FULL_EMBEDDING_DIM // ratio
        torch.manual_seed(RANDOM_SEEDS[0])

        model = LearnedEncodingClassificationModel(vocab_size, compressed_dim, config['hidden_dim'], num_classes, config['dropout']).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        epochs = config.get("epochs", 5) # Default epochs if not in scientist config
        for epoch in range(epochs):
            train_classifier(model, train_loader, optimizer, criterion, epoch, epochs, progress_placeholder)

        test_loss, test_acc = evaluate_classifier(model, test_loader, criterion)
        st.write(f"**{model_name} Test Accuracy:** {test_acc:.4f}")

        result = {"Model": model_name, "Accuracy": test_acc, "Parameters": sum(p.numel() for p in model.parameters())}
        return result, model

    def _run_full_embedding_model(self, config, vocab_size, num_classes, criterion, train_loader, val_loader, test_loader):
        """Helper for the full embedding model."""
        progress_placeholder = st.empty()
        progress_placeholder.progress(0)

        torch.manual_seed(RANDOM_SEEDS[0])
        model = FullEmbeddingClassificationModel(vocab_size, FULL_EMBEDDING_DIM, config['hidden_dim'], num_classes, config['dropout']).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        epochs = config.get("epochs", 5)
        for epoch in range(epochs):
            train_classifier(model, train_loader, optimizer, criterion, epoch, epochs, progress_placeholder)

        test_loss, test_acc = evaluate_classifier(model, test_loader, criterion)
        st.write(f"**Full Embedding Test Accuracy:** {test_acc:.4f}")

        result = {"Model": "Full Embedding", "Accuracy": test_acc, "Parameters": sum(p.numel() for p in model.parameters())}
        return result, model

    def _run_baseline_model(self, baseline_type, ratio, full_embedding_tensor, config, num_classes, criterion, train_loader, val_loader, test_loader):
        """Helper for running all pre-compressed baseline models (PCA, AE, Random)."""
        compressed_dim = FULL_EMBEDDING_DIM // ratio
        model_name = f"{baseline_type} {ratio}:1"

        with st.spinner(f"Preparing {baseline_type} compressed embeddings..."):
            if "PCA" in baseline_type:
                pca = PCA(n_components=compressed_dim)
                compressed_embeddings = pca.fit_transform(full_embedding_tensor.numpy())
            elif "Random" in baseline_type:
                projection_matrix = np.random.randn(FULL_EMBEDDING_DIM, compressed_dim)
                compressed_embeddings = full_embedding_tensor.numpy() @ projection_matrix
            elif "Autoencoder" in baseline_type:
                ae = Autoencoder(original_dim=FULL_EMBEDDING_DIM, compressed_dim=compressed_dim).to(DEVICE)
                ae_optimizer = optim.Adam(ae.parameters(), lr=1e-3)
                ae_criterion = nn.MSELoss()
                # Simplified AE training for brevity in the main loop
                for _ in range(50):
                    ae_optimizer.zero_grad()
                    outputs = ae(full_embedding_tensor.to(DEVICE))
                    loss = ae_criterion(outputs, full_embedding_tensor.to(DEVICE))
                    loss.backward()
                    ae_optimizer.step()
                compressed_embeddings = ae.encoder(full_embedding_tensor.to(DEVICE)).detach().cpu().numpy()
            else:
                return None, None

        progress_placeholder = st.empty()
        progress_placeholder.progress(0)

        torch.manual_seed(RANDOM_SEEDS[0])
        model = PrecompressedClassificationModel(
            torch.tensor(compressed_embeddings, dtype=torch.float).to(DEVICE),
            config['hidden_dim'], num_classes, config['dropout']
        ).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

        epochs = config.get("epochs", 5)
        for epoch in range(epochs):
            train_classifier(model, train_loader, optimizer, criterion, epoch, epochs, progress_placeholder)

        test_loss, test_acc = evaluate_classifier(model, test_loader, criterion)
        st.write(f"**{model_name} Test Accuracy:** {test_acc:.4f}")

        result = {"Model": model_name, "Accuracy": test_acc, "Parameters": sum(p.numel() for p in model.parameters())}
        return result, model
