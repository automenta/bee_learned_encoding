import pytest
import torch
from models import (
    LearnedEncodingClassificationModel,
    FullEmbeddingClassificationModel,
    PrecompressedClassificationModel,
    Autoencoder,
    LearnedEncodingModel, # For Language Modeling
)
# We can't easily test the QA model as it's from `transformers`
# and requires a more complex setup.

BATCH_SIZE = 4
SEQ_LEN = 10
VOCAB_SIZE = 100
HIDDEN_DIM = 32
NUM_CLASSES = 2
EMBEDDING_DIM = 64

@pytest.fixture
def dummy_input():
    return torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))

def test_learned_encoding_classification_model(dummy_input):
    model = LearnedEncodingClassificationModel(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES)
    output = model(dummy_input)
    assert output.shape == (BATCH_SIZE, NUM_CLASSES)
    assert model.get_embedding_matrix().shape == (VOCAB_SIZE, EMBEDDING_DIM)

def test_full_embedding_classification_model(dummy_input):
    model = FullEmbeddingClassificationModel(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES)
    output = model(dummy_input)
    assert output.shape == (BATCH_SIZE, NUM_CLASSES)
    assert model.get_embedding_matrix().shape == (VOCAB_SIZE, EMBEDDING_DIM)

def test_precompressed_classification_model(dummy_input):
    compressed_embeddings = torch.randn(VOCAB_SIZE, EMBEDDING_DIM)
    model = PrecompressedClassificationModel(compressed_embeddings, HIDDEN_DIM, NUM_CLASSES)
    output = model(dummy_input)
    assert output.shape == (BATCH_SIZE, NUM_CLASSES)
    assert torch.equal(model.get_embedding_matrix(), compressed_embeddings)

def test_autoencoder():
    original_dim = 128
    compressed_dim = 32
    model = Autoencoder(original_dim, compressed_dim)
    dummy_tensor = torch.randn(BATCH_SIZE, original_dim)
    output = model(dummy_tensor)
    assert output.shape == (BATCH_SIZE, original_dim)

def test_learned_encoding_lm_model():
    # Language models expect [seq_len, batch_size]
    dummy_input_lm = torch.randint(0, VOCAB_SIZE, (SEQ_LEN, BATCH_SIZE))
    model = LearnedEncodingModel(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        nhead=2,
        nlayers=2,
        nhid=HIDDEN_DIM
    )
    output = model(dummy_input_lm)
    # Output shape should be [seq_len, batch_size, vocab_size]
    assert output.shape == (SEQ_LEN, BATCH_SIZE, VOCAB_SIZE)
