import pytest
from unittest.mock import MagicMock

# Mock streamlit before importing the tasks
import sys
sys.modules['streamlit'] = MagicMock()

from tasks.classification_task import ClassificationTask
from tasks.languagemodeling_task import LanguageModelingTask
from tasks.questionanswering_task import QuestionAnsweringTask


def test_classification_task_display_options(mocker):
    """Tests the display_options method for ClassificationTask."""
    mock_st = mocker.patch('tasks.classification_task.st')
    task = ClassificationTask()
    # Mock the return value of text_input to be a valid string
    mock_st.sidebar.text_input.return_value = "2, 4, 8"
    config = task.display_options()
    assert isinstance(config, dict)
    assert "dataset" in config
    assert "models" in config
    assert "compression_ratios" in config
    assert isinstance(config["compression_ratios"], list)

def test_languagemodeling_task_display_options(mocker):
    """Tests the display_options method for LanguageModelingTask."""
    mocker.patch('tasks.languagemodeling_task.st')
    task = LanguageModelingTask()
    config = task.display_options()
    assert isinstance(config, dict)
    assert "learning_rate" in config
    assert "embedding_dim" in config

def test_questionanswering_task_display_options(mocker):
    """Tests the display_options method for QuestionAnsweringTask."""
    mocker.patch('tasks.questionanswering_task.st')
    task = QuestionAnsweringTask()
    config = task.display_options()
    assert isinstance(config, dict)
    assert "model_name" in config
    assert "epochs" in config
