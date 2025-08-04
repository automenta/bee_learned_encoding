import streamlit as st

def main():
    st.set_page_config(layout="wide")
    st.title("🔬 Encoding Workstation")

    st.sidebar.title("Configuration")

    # Task and Dataset
    st.sidebar.header("1. Task and Dataset")
    task = st.sidebar.selectbox("Select Task", ["Classification", "NER"])

    if task == "Classification":
        dataset = st.sidebar.selectbox("Select Dataset", ["IMDB", "AG_NEWS"])
    elif task == "NER":
        dataset = st.sidebar.selectbox("Select Dataset", ["CoNLL2003"])
    else:
        dataset = None

    # Model Selection
    st.sidebar.header("2. Model Selection")
    available_models = [
        "Full Embedding",
        "Learned Encoding",
        "Autoencoder Baseline",
        "PCA Baseline",
        "Random Baseline"
    ]
    selected_models = st.sidebar.multiselect("Select Models to Compare", available_models, default=["Full Embedding", "Learned Encoding"])

    # Hyperparameters
    st.sidebar.header("3. Hyperparameters")
    learning_rate = st.sidebar.number_input("Learning Rate", min_value=1e-6, max_value=1e-1, value=1e-3, format="%.e")
    hidden_dim = st.sidebar.select_slider("Hidden Dimensions", options=[64, 128, 256, 512], value=128)
    dropout = st.sidebar.slider("Dropout Rate", min_value=0.0, max_value=0.9, value=0.5, step=0.1)
    epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=100, value=5)

    # Compression Settings
    st.sidebar.header("4. Compression")
    compression_ratios_str = st.sidebar.text_input("Compression Ratios (comma-separated)", "2, 4, 8")
    try:
        compression_ratios = [int(r.strip()) for r in compression_ratios_str.split(',')]
    except ValueError:
        st.sidebar.error("Please enter a valid comma-separated list of integers.")
        compression_ratios = []


    st.header("Experiment Configuration")
    st.write(f"**Task:** `{task}`")
    st.write(f"**Dataset:** `{dataset}`")
    st.write(f"**Models:** `{', '.join(selected_models)}`")
    st.write(f"**Hyperparameters:**")
    st.json({
        "learning_rate": learning_rate,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "epochs": epochs
    })
    st.write(f"**Compression Ratios:** `{compression_ratios}`")

    if st.button("Run Experiment"):
        st.header("Experiment Results")

        config = {
            "task": task,
            "dataset": dataset,
            "models": selected_models,
            "learning_rate": learning_rate,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "epochs": epochs,
            "compression_ratios": compression_ratios
        }

        # Create placeholders for progress bars
        progress_placeholders = {}
        if "Full Embedding" in selected_models:
            progress_placeholders['full'] = st.empty()
        if "Learned Encoding" in selected_models:
            for ratio in compression_ratios:
                progress_placeholders[f'learned_{ratio}'] = st.empty()

        from experiment_runner import run_classification_experiment, generate_tsne_visualization
        results_df, trained_models, vocab = run_classification_experiment(config, progress_placeholders)

        st.dataframe(results_df)

        if not results_df.empty:
            st.header("Results Visualization")

            # Bar chart of accuracies
            st.subheader("Model Accuracy Comparison")
            chart_data = results_df.set_index('Model')['Accuracy']
            st.bar_chart(chart_data)

            # Memory savings
            st.subheader("Parameter Count and Memory Savings")
            if 'Full Embedding' in results_df['Model'].values:
                full_embedding_params = results_df[results_df['Model'] == 'Full Embedding']['Parameters'].iloc[0]
                results_df['Memory Savings (%)'] = 100 * (1 - results_df['Parameters'] / full_embedding_params)
                st.dataframe(results_df[['Model', 'Parameters', 'Memory Savings (%)']].style.format({'Memory Savings (%)': "{:.2f}"}))
            else:
                st.dataframe(results_df[['Model', 'Parameters']])

            st.header("Embedding Visualization")
            model_to_visualize = st.selectbox("Select Model to Visualize", options=list(trained_models.keys()))

            if st.button("Generate t-SNE Plot"):
                with st.spinner("Generating t-SNE plot... This may take a moment."):
                    model = trained_models[model_to_visualize]
                    embedding_matrix = model.get_embedding_matrix()
                    fig = generate_tsne_visualization(embedding_matrix.cpu().numpy(), vocab)
                    st.pyplot(fig)

if __name__ == "__main__":
    main()
