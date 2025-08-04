import streamlit as st
import os
import importlib.util
import inspect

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
        st.header("Experiment Results")
        try:
            selected_task.run_experiment(config)
        except Exception as e:
            st.error(f"An error occurred during the experiment: {e}")
            # Optionally, log the full traceback for debugging
            # st.exception(e)


if __name__ == "__main__":
    main()
