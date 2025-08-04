import streamlit as st
import pandas as pd
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args

class Scientist:
    """
    An autonomous agent for hyperparameter optimization.
    """
    def __init__(self, task, search_space, base_config, n_calls=20):
        """
        Initializes the Scientist.

        Args:
            task: The task to optimize (e.g., ClassificationTask).
            search_space: A list of dimensions for the search (from skopt.space).
            base_config (dict): A dictionary with non-tunable parameters (e.g., dataset).
            n_calls (int): The number of optimization iterations to run.
        """
        self.task = task
        self.search_space = search_space
        self.base_config = base_config
        self.n_calls = n_calls
        self.results = []
        self.best_params = None
        self.best_metric = -float('inf')
        self.metric = "Accuracy" # Default metric

    def run_optimization(self):
        """
        Runs the hyperparameter optimization loop.
        """
        st.info(f"🚀 Scientist activated! Running {self.n_calls} optimization trials for the '{self.task.name}' task.")

        progress_bar = st.progress(0)
        status_text = st.empty()

        @use_named_args(self.search_space)
        def objective(**params):
            current_trial = len(self.results) + 1
            status_text.info(f"Running trial {current_trial}/{self.n_calls}...")

            config = self._prepare_config(params)

            # st.write(f"Running trial with parameters: `{config}`")

            results_payload = self.task.run_experiment(config)

            try:
                # Heuristic: find the best metric from the results dataframe.
                # Assumes higher is better. This can be customized in the future.
                metric_value = results_payload['results_df'][self.metric].max()
                st.write(f"Trial {current_trial} Result -> {self.metric}: {metric_value:.4f}")
            except (KeyError, TypeError, ValueError):
                st.warning(f"Could not determine '{self.metric}' from experiment results. Using 0.")
                metric_value = 0.0

            self.results.append({**params, self.metric.lower(): metric_value})

            if metric_value > self.best_metric:
                self.best_metric = metric_value
                self.best_params = params
                status_text.success(f"New best {self.metric} found: {self.best_metric:.4f} in trial {current_trial}!")


            progress_bar.progress(current_trial / self.n_calls)
            return -metric_value

        self.result = gp_minimize(
            func=objective,
            dimensions=self.search_space,
            n_calls=self.n_calls,
            random_state=42
        )

        status_text.success("Optimization complete!")
        progress_bar.empty()

        return self.get_results_summary()

    def _prepare_config(self, params):
        """
        Prepares the config dictionary for the task's run_experiment method
        by combining the base config with the hyperparameters from the optimizer.
        """
        config = self.base_config.copy()
        config.update(params)
        return config

    def get_results_summary(self):
        """
        Returns a summary of the optimization results.
        """
        # Create a list of dictionaries for the best parameters for display
        best_params_dict = {dim.name: val for dim, val in zip(self.search_space, self.result.x)}

        # Create a DataFrame and sort by the metric
        results_df = pd.DataFrame(self.results)
        if not results_df.empty:
            results_df = results_df.sort_values(by=self.metric.lower(), ascending=False)

        summary = {
            "best_params": best_params_dict,
            "best_accuracy": -self.result.fun if self.result else "N/A",
            "all_trials": results_df
        }
        return summary
