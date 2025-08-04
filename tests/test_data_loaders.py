import pytest
import torch
from torch.utils.data import DataLoader
from unittest.mock import MagicMock, patch
from datasets import Dataset, DatasetDict, Features, Value, ClassLabel
import os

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
    # Create a mock Dataset object
    def create_mock_dataset(data, num_classes=2):
        names = [f"class_{i}" for i in range(num_classes)]
        features = Features({'text': Value(dtype='string'), 'label': ClassLabel(num_classes=num_classes, names=names)})
        return Dataset.from_dict(data, features=features)

    mock_train_data = {'text': ['a', 'b', 'c', 'd', 'e', 'f'], 'label': [0, 1, 0, 1, 0, 1]}
    mock_test_data = {'text': ['g', 'h'], 'label': [1, 0]}

    mock_train_dataset = create_mock_dataset(mock_train_data, num_classes=2)
    mock_test_dataset = create_mock_dataset(mock_test_data, num_classes=2)

    mock_dataset_dict = DatasetDict({
        'train': mock_train_dataset,
        'test': mock_test_dataset
    })

    mocker.patch('data_loaders.load_dataset', return_value=mock_dataset_dict)
    return mock_dataset_dict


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
    assert isinstance(vocab, Vocab)
    assert isinstance(num_classes, int)

    # Check a batch
    labels, texts = next(iter(train_loader))
    assert labels.shape[0] > 0
    assert texts.shape[0] > 0
    assert labels.device.type == "cpu"
    assert texts.device.type == "cpu"

def test_get_ptb_data(mock_requests_get, tmp_path):
    """Tests the Penn Treebank data loader."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "ptb.train.txt").write_text("a b c")
    (data_dir / "ptb.valid.txt").write_text("d e f")
    (data_dir / "ptb.test.txt").write_text("g h i")

    original_join = os.path.join
    def side_effect(*args):
        if args[0] == 'data':
            return data_dir / args[-1]
        return original_join(*args)

    with patch("data_loaders.os.path.join", side_effect=side_effect):
        train_data, val_data, test_data, vocab = get_ptb_data(batch_size=3, device="cpu")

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

    # Mock the dataset loading
    mock_squad_data = {
        'question': ['What is your name?'],
        'context': ['My name is Jules.'],
        'answers': [{'text': ['Jules'], 'answer_start': [11]}]
    }
    mock_dataset = Dataset.from_dict(mock_squad_data)
    mock_dataset_dict = DatasetDict({'train': mock_dataset, 'validation': mock_dataset})

    mocker.patch('data_loaders.load_dataset', return_value=mock_dataset_dict)


def test_get_squad_data(mock_squad_preprocessing):
    """Tests the SQuAD data loader."""
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_loader, val_loader, raw_val_dataset = get_squad_data(tokenizer, batch_size=1)

    assert isinstance(train_loader, DataLoader)
    assert isinstance(val_loader, DataLoader)
    assert raw_val_dataset is not None

    batch = next(iter(train_loader))
    assert 'input_ids' in batch
    assert 'attention_mask' in batch
    assert 'start_positions' in batch
    assert 'end_positions' in batch
    assert batch['input_ids'].shape[0] == 1
