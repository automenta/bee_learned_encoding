import streamlit as st
import os
import importlib.util
import inspect
import pandas as pd

from tasks.base_task import Task

def load_tasks_from_directory(directory):
    """Dynamically load Task classes from a directory."""
    tasks = {}
    if not os.path.exists(directory):
        return tasks

    for filename in os.listdir(directory):
        # Ignore __init__.py and other non-task files
        if filename.endswith(".py") and not filename.startswith("__"):
            module_name = f"tasks.{filename[:-3]}"

            # Import the module
            module = importlib.import_module(module_name)

            # Find all Task subclasses in the module
            for name, obj in inspect.getmembers(module):
                if inspect.isclass(obj) and issubclass(obj, Task) and obj is not Task:
                    task_instance = obj()
                    tasks[task_instance.name] = task_instance
    return tasks

def main():
    st.set_page_config(layout="wide")
    st.title("🔬 Sentient Encoding Workstation")

    # --- Load all available tasks ---
    available_tasks = load_tasks_from_directory("tasks")

    if not available_tasks:
        st.error("No tasks found! Make sure the `tasks` directory is populated.")
        return

    st.sidebar.title("Configuration")

    # --- Task Selection ---
    st.sidebar.header("1. Select Task")
    # Sort tasks alphabetically for consistent ordering
    sorted_task_names = sorted(available_tasks.keys())
    task_name = st.sidebar.selectbox("Select the research task", sorted_task_names)
    selected_task = available_tasks[task_name]

    # --- Task-Specific Options ---
    st.sidebar.header(f"2. {selected_task.name} Options")
    config = selected_task.display_options()
    config["task"] = selected_task.name

    # --- Main panel ---
    st.header("Experiment Configuration")
    st.json(config)

    if st.button(f"Run {selected_task.name} Experiment"):
        # This header remains to show users that logs will appear here.
        st.header("Experiment Progress")
        try:
            # Tasks now return a results dictionary.
            results = selected_task.run_experiment(config)

            # The new display functions are called here.
            display_results(results)

        except Exception as e:
            st.error(f"An error occurred during the experiment: {e}")
            # For easier debugging, show the full traceback
            st.exception(e)


def display_results(results):
    """
    Main function to route to the correct result display function based on task type.
    """
    if not results or results.get("results_df", pd.DataFrame()).empty:
        st.warning("Experiment did not produce any results.")
        return

    # Add a clear separator and header for the final results section.
    st.markdown("---")
    st.header("📊 Final Results & Visualizations")

    task_type = results.get("type")
    if task_type == "classification":
        display_classification_results(results)
    elif task_type == "language-modeling":
        display_lm_results(results)
    elif task_type == "question-answering":
        display_qa_results(results)
    else:
        st.warning("Unknown result type. Displaying raw data.")
        st.json(results)

def display_classification_results(results):
    """Display rich results for classification tasks."""
    results_df = results["results_df"]
    trained_models = results["trained_models"]
    vocab = results["vocab"]

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Summary Table", "🏆 Accuracy Comparison", "🧠 Parameter Comparison", "🔍 Embedding Visualizer"])

    with tab1:
        st.dataframe(results_df.style.highlight_max(subset=['Accuracy'], color='lightgreen').format({"Accuracy": "{:.4f}"}))

    with tab2:
        st.subheader("Model Accuracy")
        st.bar_chart(results_df.set_index("Model")["Accuracy"])
        st.caption("Higher is better.")

    with tab3:
        st.subheader("Model Size (Number of Parameters)")
        st.bar_chart(results_df.set_index("Model")["Parameters"])
        st.caption("Lower is better.")

    with tab4:
        st.subheader("t-SNE Visualization of Word Embeddings")
        st.info("Select a model to view its t-SNE embedding plot. This helps visualize how the model 'understands' word relationships.")

        # Check if there are models with embeddings to visualize
        models_with_embeddings = [name for name, model in trained_models.items() if hasattr(model, 'get_embedding_matrix')]

        if not models_with_embeddings:
            st.warning("No models with visualizable embeddings were trained.")
            return

        model_name = st.selectbox("Select Model", options=models_with_embeddings)

        if model_name:
            with st.spinner(f"Generating t-SNE plot for {model_name}..."):
                from experiment_runner import generate_tsne_visualization # Avoid circular import issues
                model = trained_models[model_name]
                embedding_matrix = model.get_embedding_matrix().cpu().detach()
                fig = generate_tsne_visualization(embedding_matrix, vocab)
                st.pyplot(fig)

def display_lm_results(results):
    """Display rich results for language modeling tasks."""
    results_df = results["results_df"]
    history_df = results["history"]

    tab1, tab2 = st.tabs(["📈 Summary Table", "📉 Training History"])

    with tab1:
        st.dataframe(results_df.style.highlight_min(subset=['Test Perplexity'], color='lightgreen').format({"Test Loss": "{:.4f}", "Test Perplexity": "{:.2f}"}))

    with tab2:
        st.subheader("Training & Validation Loss Over Epochs")
        st.line_chart(history_df.set_index("epoch")[['train_loss', 'val_loss']])
        st.subheader("Validation Perplexity Over Epochs")
        st.line_chart(history_df.set_index("epoch")[['val_ppl']])
        st.caption("Lower is better for all metrics.")

def display_qa_results(results):
    """Display rich results for question answering tasks."""
    results_df = results["results_df"]
    history_df = results["history"]

    tab1, tab2, tab3 = st.tabs(["📈 Summary Table", "🏆 Performance Comparison", "📉 Training History"])

    with tab1:
        st.dataframe(results_df.style.highlight_max(subset=['Exact Match', 'F1 Score'], color='lightgreen').format({"Exact Match": "{:.4f}", "F1 Score": "{:.4f}"}))

    with tab2:
        st.subheader("Model Performance (EM and F1 Score)")
        # Prepare data for grouped bar chart
        chart_df = results_df[["Model", "Exact Match", "F1 Score"]].set_index("Model")
        st.bar_chart(chart_df)
        st.caption("Higher is better.")

    with tab3:
        st.subheader("Validation Performance Over Epochs")
        st.line_chart(history_df.set_index("epoch")[['em_score', 'f1_score']])
        st.caption("Higher is better.")


if __name__ == "__main__":
    main()
