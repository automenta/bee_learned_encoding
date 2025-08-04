import torch
from tasks import ClassificationTask
from experiment_runner import DEVICE

def verify():
    print("Verifying ClassificationTask...")
    task = ClassificationTask()

    # Sample configuration, as would be selected in the UI
    config = {
        "dataset": "AG_NEWS",
        "models": ["Learned Encoding"],
        "learning_rate": 1e-4,
        "hidden_dim": 128,
        "dropout": 0.3,
        "epochs": 1, # Only one epoch to speed up verification
        "compression_ratios": [4] # Single ratio for speed
    }

    print("Configuration:")
    print(config)

    # Mock Streamlit's UI components that are used in the task
    # This is a common technique for testing Streamlit apps without a browser
    import streamlit as st
    from unittest.mock import MagicMock

    st.info = MagicMock()
    st.success = MagicMock()
    st.error = MagicMock()
    st.expander = MagicMock()
    st.write = MagicMock()
    st.dataframe = MagicMock()
    st.line_chart = MagicMock()
    st.pyplot = MagicMock()
    st.spinner = MagicMock()
    st.progress = MagicMock()

    # The expander needs to be a context manager
    st.expander.return_value.__enter__ = MagicMock(return_value=None)
    st.expander.return_value.__exit__ = MagicMock(return_value=None)

    # The spinner needs to be a context manager
    st.spinner.return_value.__enter__ = MagicMock(return_value=None)
    st.spinner.return_value.__exit__ = MagicMock(return_value=None)

    print("\nRunning experiment...")
    try:
        task.run_experiment(config)
        print("\nClassification task verification finished successfully!")
    except Exception as e:
        print(f"\nAn error occurred during experiment execution: {e}")
        raise

if __name__ == "__main__":
    verify()
