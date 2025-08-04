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

    def get_search_space(self):
        """Return the hyperparameter search space for the scientist."""
        raise NotImplementedError
