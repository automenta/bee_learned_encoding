import pytest
import torch
from torch.utils.data import DataLoader
from unittest.mock import MagicMock, patch

# Mock the DEVICE constant before it's imported by other modules
import experiment_runner
experiment_runner.DEVICE = "cpu"

from data_loaders import (
    get_classification_data,
    get_ptb_data,
    get_squad_data,
    Vocab
)
from transformers import AutoTokenizer

# Since we are not in a real git repo, the downloads will fail.
# We need to mock the external calls.

@pytest.fixture
def mock_hf_datasets(mocker):
    """Mocks the load_dataset function from the huggingface datasets library."""
    mock_dataset = MagicMock()
    # Mock dataset splitting and structure
    mock_dataset.train_test_split.return_value = {'train': [1,2,3], 'test': [4,5,6]}
    mocker.patch('data_loaders.load_dataset', return_value={
        'train': mock_dataset,
        'test': [7,8,9]
    })

@pytest.fixture
def mock_requests_get(mocker):
    """Mocks requests.get to avoid network calls."""
    mock_response = MagicMock()
    mock_response.text = "This is a line of text.\nAnother line of text."
    mocker.patch('requests.get', return_value=mock_response)

@pytest.mark.parametrize("dataset_name", ["imdb", "ag_news"])
def test_get_classification_data(mock_hf_datasets, dataset_name):
    """Tests the classification data loader."""
    train_loader, val_loader, test_loader, vocab, num_classes = get_classification_data(
        dataset_name=dataset_name, batch_size=2, device="cpu"
    )
    assert isinstance(train_loader, DataLoader)
    assert isinstance(val_loader, DataLoader)
    assert isinstance(test_loader, DataLoader)
    assert 'torchtext.vocab.Vocab' in str(type(vocab)) # Check type without direct import
    assert isinstance(num_classes, int)

    # Check a batch
    labels, texts = next(iter(train_loader))
    assert labels.shape[0] == 2
    assert texts.shape[0] == 2
    assert labels.device.type == "cpu"
    assert texts.device.type == "cpu"

def test_get_ptb_data(mock_requests_get, tmp_path):
    """Tests the Penn Treebank data loader."""
    # Patch os.path.join to use a temporary directory
    with patch('os.path.join', lambda a, b: tmp_path / b):
        train_data, val_data, test_data, vocab = get_ptb_data(batch_size=5, device="cpu")

    assert isinstance(train_data, torch.Tensor)
    assert isinstance(val_data, torch.Tensor)
    assert isinstance(test_data, torch.Tensor)
    assert isinstance(vocab, Vocab)
    assert train_data.device.type == "cpu"

@pytest.fixture
def mock_squad_preprocessing(mocker):
    """Mocks the complex preprocessing in get_squad_data"""
    # Mock the tokenizer
    mock_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    mocker.patch('transformers.AutoTokenizer.from_pretrained', return_value=mock_tokenizer)

    # Mock the dataset loading and mapping
    mock_processed_dataset = MagicMock()
    mock_processed_dataset.set_format = MagicMock()

    mock_dataset = MagicMock()
    mock_dataset.map.return_value = {
        "train": mock_processed_dataset,
        "validation": mock_processed_dataset
    }
    mocker.patch('data_loaders.load_dataset', return_value={
        "train": [1,2,3], "validation": [4,5,6]
    })

    # We need to mock the mapping part which is complex
    def dummy_map(function, batched, remove_columns):
        # Just return something that can be indexed
        return {
            'train': [
                {'input_ids': [1,2], 'attention_mask': [1,1], 'start_positions': 0, 'end_positions': 1}
                for _ in range(5)
            ],
            'validation': [
                {'input_ids': [1,2], 'attention_mask': [1,1], 'start_positions': 0, 'end_positions': 1}
                for _ in range(5)
            ]
        }
    mocker.patch('datasets.Dataset.map', new=dummy_map)
    mocker.patch('datasets.arrow_dataset.Dataset.set_format', new=MagicMock())


def test_get_squad_data(mock_squad_preprocessing):
    """Tests the SQuAD data loader."""
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_loader, val_loader, raw_val_dataset = get_squad_data(tokenizer, batch_size=2)

    assert isinstance(train_loader, DataLoader)
    assert isinstance(val_loader, DataLoader)
    assert raw_val_dataset is not None

    batch = next(iter(train_loader))
    assert 'input_ids' in batch
    assert 'attention_mask' in batch
    assert 'start_positions' in batch
    assert 'end_positions' in batch
    assert batch['input_ids'].shape[0] == 2
