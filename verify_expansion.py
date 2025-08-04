import os
import importlib.util
from unittest.mock import MagicMock
import streamlit as st

from scout import Scout
from scaffolder import Scaffolder
from experiment_runner import DEVICE

def verify_expansion():
    print("Verifying Paradigm Expansion...")

    scout = Scout()
    scaffolder = Scaffolder()

    paradigms = scout.find_paradigms()
    lm_paradigm = next((p for p in paradigms if p['task_type'] == 'LanguageModeling'), None)

    if not lm_paradigm:
        print("ERROR: LanguageModeling paradigm not found.")
        return

    print(f"Found paradigm: {lm_paradigm['name']}")

    # --- 1. Generate and save the task code ---
    task_code = scaffolder.generate_task_code(lm_paradigm)

    if not os.path.exists("generated_tasks"):
        os.makedirs("generated_tasks")

    init_path = os.path.join("generated_tasks", "__init__.py")
    if not os.path.exists(init_path):
        with open(init_path, "w") as f:
            pass

    filename = f"generated_{lm_paradigm['task_type'].lower()}_task.py"
    filepath = os.path.join("generated_tasks", filename)
    with open(filepath, "w") as f:
        f.write(task_code)

    print(f"Saved generated task to {filepath}")

    # --- 2. Dynamically load and run the new task ---

    # Load the new module
    module_name = filename[:-3]
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Find the task class in the new module
    NewTask = None
    for item_name in dir(module):
        item = getattr(module, item_name)
        if isinstance(item, type) and item.__name__ == "LanguageModelingTask":
            NewTask = item
            break

    if not NewTask:
        print("ERROR: Could not find LanguageModelingTask in generated module.")
        return

    task_instance = NewTask()
    print(f"Successfully loaded new task: {task_instance.name}")

    # --- 3. Run the new task's experiment ---

    # Mock streamlit
    st.info = MagicMock()
    st.success = MagicMock()
    st.write = MagicMock()
    st.dataframe = MagicMock()
    st.line_chart = MagicMock()
    st.empty = MagicMock()

    # A sample config for the language model
    config = {
        "learning_rate": 1e-4,
        "epochs": 1,
        "nhead": 2,
        "nlayers": 2,
        "nhid": 256,
        "dropout": 0.2
    }

    print("\nRunning generated experiment...")
    try:
        task_instance.run_experiment(config)
        print("\nParadigm expansion verification finished successfully!")
    except Exception as e:
        print(f"An error occurred during generated experiment execution: {e}")
        raise

if __name__ == "__main__":
    verify_expansion()
