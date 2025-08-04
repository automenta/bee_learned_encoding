import streamlit as st
import os
import importlib.util
import inspect
import pandas as pd
import plotly.express as px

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

from scientist import Scientist
from skopt.space import Real, Integer, Categorical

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
    sorted_task_names = sorted(available_tasks.keys())
    task_name = st.sidebar.selectbox("Select the research task", sorted_task_names)
    selected_task = available_tasks[task_name]

    # --- Mode Selection ---
    st.sidebar.header("2. Select Mode")
    mode = st.sidebar.radio("Choose your interaction mode:", ("Manual Experiment", "Autonomous Scientist"))

    if mode == "Manual Experiment":
        run_manual_experiment_ui(selected_task)
    elif mode == "Autonomous Scientist":
        run_scientist_ui(selected_task)


def run_manual_experiment_ui(selected_task):
    """The UI for running a single, manually configured experiment."""
    st.sidebar.header(f"3. {selected_task.name} Options")
    config = selected_task.display_options()
    config["task"] = selected_task.name

    st.header("🔬 Manual Experiment")
    st.subheader("Experiment Configuration")
    st.json(config)

    if st.button(f"Run {selected_task.name} Experiment"):
        st.header("Experiment Progress")
        try:
            results = selected_task.run_experiment(config)
            display_results(results)
        except Exception as e:
            st.error(f"An error occurred during the experiment: {e}")
            st.exception(e)

def run_scientist_ui(selected_task):
    """The UI for the Autonomous Scientist mode."""
    st.header("🤖 Autonomous Scientist")
    st.info(f"This mode uses Bayesian Optimization to automatically find the best hyperparameters for the **{selected_task.name}** task, focusing on the **Learned Encoding** model.")

    try:
        search_space = selected_task.get_search_space()
    except NotImplementedError:
        st.error(f"The selected task '{selected_task.name}' does not support the Autonomous Scientist mode yet.")
        return

    st.sidebar.header("3. Scientist Configuration")

    # --- Scientist-specific settings ---
    dataset = st.sidebar.selectbox("Select Dataset", ["IMDB", "AG_NEWS"], key="scientist_dataset")
    n_calls = st.sidebar.slider("Number of Optimization Trials", min_value=5, max_value=100, value=20, step=5)
    epochs_per_trial = st.sidebar.number_input("Epochs per Trial", min_value=1, max_value=20, value=5)

    st.subheader("Hyperparameter Search Space")
    st.markdown("The Scientist will explore the following hyperparameter ranges:")

    # Display the search space in a readable format
    for dim in search_space:
        if isinstance(dim, Real):
            st.write(f"- **{dim.name}**: from `{dim.low}` to `{dim.high}` (log scale)")
        elif isinstance(dim, Integer):
            st.write(f"- **{dim.name}**: from `{dim.low}` to `{dim.high}`")
        elif isinstance(dim, Categorical):
             st.write(f"- **{dim.name}**: one of `{dim.categories}`")

    if st.button("🚀 Launch Scientist"):
        # The scientist needs a base config
        base_config = {
            "dataset": dataset,
            "epochs": epochs_per_trial,
        }

        scientist = Scientist(
            task=selected_task,
            search_space=search_space,
            n_calls=n_calls,
            base_config=base_config
        )

        results_summary = scientist.run_optimization()

        st.header("🏆 Optimization Results Dashboard")
        display_scientist_results(results_summary)

def display_scientist_results(results_summary):
    """A dedicated function to display the rich results from the scientist."""

    all_trials_df = results_summary['all_trials']
    if all_trials_df.empty:
        st.warning("The scientist did not produce any results.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["🏆 Best Result", "📈 All Trials", "📊 Hyperparameter Importance", "📉 Optimization Progress"])

    with tab1:
        st.subheader("Best Performing Configuration")
        st.success(f"**Best Accuracy Found:** {results_summary['best_accuracy']:.4f}")
        st.write("**Best Hyperparameters:**")
        st.json(results_summary['best_params'])
        st.markdown("This combination of hyperparameters yielded the highest accuracy during the optimization process.")

    with tab2:
        st.subheader("Full Results for All Trials")
        st.dataframe(all_trials_df.style.highlight_max(subset=['accuracy'], color='lightgreen').format({"accuracy": "{:.4f}"}))
        st.caption("The table above shows the performance of every hyperparameter combination tested by the scientist.")

    with tab3:
        st.subheader("Parallel Coordinates Plot of Hyperparameters")
        st.info("This plot helps visualize the relationship between hyperparameters and the final accuracy. Lines that lead to high accuracy scores reveal which hyperparameter values are most effective.")

        # Ensure there's data to plot
        if 'accuracy' in all_trials_df.columns and not all_trials_df.empty:
            fig = px.parallel_coordinates(
                all_trials_df,
                color="accuracy",
                labels={col: col.replace('_', ' ').title() for col in all_trials_df.columns},
                color_continuous_scale=px.colors.sequential.Viridis,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Not enough data to generate the hyperparameter importance plot.")

    with tab4:
        st.subheader("Accuracy Improvement Over Trials")
        st.line_chart(all_trials_df['accuracy'])
        st.caption("This chart shows the accuracy of each trial as the optimizer explored the search space. It is not expected to always go up, as the optimizer explores new, potentially worse, regions.")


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
