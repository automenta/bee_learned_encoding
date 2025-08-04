import streamlit as st
import os
import importlib.util

from tasks import ClassificationTask
from scout import Scout
from scaffolder import Scaffolder

def load_tasks_from_directory(directory):
    """Dynamically load Task classes from a directory."""
    tasks = {}
    if not os.path.exists(directory):
        return tasks

    for filename in os.listdir(directory):
        if filename.endswith(".py"):
            module_name = filename[:-3]
            filepath = os.path.join(directory, filename)

            spec = importlib.util.spec_from_file_location(module_name, filepath)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            for item_name in dir(module):
                item = getattr(module, item_name)
                # Check if it's a class, a subclass of Task, and not the base Task itself
                if isinstance(item, type) and issubclass(item, ClassificationTask.__base__) and item is not ClassificationTask.__base__:
                    task_instance = item()
                    tasks[task_instance.name] = task_instance
    return tasks

def main():
    st.set_page_config(layout="wide")
    st.title("🔬 Sentient Encoding Workstation")
    st.subheader("A Self-Expanding Research Ecosystem")

    # --- Initialize core components ---
    scout = Scout()
    scaffolder = Scaffolder()

    # --- Load existing tasks ---
    # Start with built-in tasks
    available_tasks = {"Classification": ClassificationTask()}
    # Load dynamically generated tasks
    generated_tasks = load_tasks_from_directory("generated_tasks")
    available_tasks.update(generated_tasks)

    st.sidebar.title("Configuration")

    # --- Task Selection ---
    st.sidebar.header("1. Select Task")
    task_name = st.sidebar.selectbox("Select the research task", list(available_tasks.keys()))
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
        selected_task.run_experiment(config)

    # --- Paradigm Discovery and Curation ---
    st.sidebar.title("Paradigm Expansion")
    st.sidebar.info("Discover and integrate new research paradigms.")

    if st.sidebar.button("Scan for New Paradigms"):
        st.session_state.found_paradigms = scout.find_paradigms()

    if 'found_paradigms' in st.session_state:
        st.sidebar.header("Discovered Paradigms")
        for paradigm in st.session_state.found_paradigms:
            with st.sidebar.expander(f"{paradigm['name']}"):
                st.write(paradigm['description'])
                if st.button(f"Integrate '{paradigm['name']}'"):
                    st.info(f"Integrating {paradigm['name']}...")

                    # 1. Generate code
                    task_code = scaffolder.generate_task_code(paradigm)

                    # 2. Save to file
                    if not os.path.exists("generated_tasks"):
                        os.makedirs("generated_tasks")

                    # Ensure the directory is a Python package
                    init_path = os.path.join("generated_tasks", "__init__.py")
                    if not os.path.exists(init_path):
                        with open(init_path, "w") as f:
                            pass  # Create an empty __init__.py

                    filename = f"generated_{paradigm['task_type'].lower()}_task.py"
                    filepath = os.path.join("generated_tasks", filename)
                    with open(filepath, "w") as f:
                        f.write(task_code)

                    st.success(f"'{paradigm['name']}' has been integrated! Please refresh the page to see it in the task list.")
                    # In a real app, we might trigger a refresh or update the state more gracefully
                    st.experimental_rerun()


if __name__ == "__main__":
    main()
