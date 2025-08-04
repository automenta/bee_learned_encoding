import torch
from torch.utils.data import DataLoader
from torchtext.datasets import PennTreebank, WikiText2, IMDB
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from functools import partial
import torch.nn as nn

# --- Language Modeling Data Functions ---

def get_data_tensor(dataset, vocab, tokenizer):
    """Tokenizes and numericalizes the dataset into a single tensor for LM."""
    data = []
    for item in dataset:
        if item.strip() == '':
            continue
        data.extend(vocab(tokenizer(item)))
    return torch.tensor(data, dtype=torch.long)

def batchify(data: torch.Tensor, bsz: int, device: str):
    """Arranges the LM data into bsz separate sequences."""
    seq_len = data.size(0) // bsz
    data = data[:seq_len * bsz]
    data = data.view(bsz, seq_len).t().contiguous()
    return data.to(device)

def get_penn_treebank_data(batch_size: int, device: str, vocab_size: int = 10000):
    """Downloads, processes, and batches the PennTreebank dataset."""
    print("Fetching Penn Treebank dataset...")
    try:
        train_iter, val_iter, test_iter = PennTreebank()
    except Exception as e:
        print(f"Failed to download Penn Treebank: {e}")
        dummy_text = ["hello world this is a test"] * 1000
        train_iter, val_iter, test_iter = (dummy_text, dummy_text[:100], dummy_text[:100])

    tokenizer = get_tokenizer('basic_english')
    vocab = build_vocab_from_iterator(map(tokenizer, train_iter), specials=['<unk>'], max_tokens=vocab_size)
    vocab.set_default_index(vocab['<unk>'])

    train_data = batchify(get_data_tensor(train_iter, vocab, tokenizer), batch_size, device)
    val_data = batchify(get_data_tensor(val_iter, vocab, tokenizer), batch_size, device)
    test_data = batchify(get_data_tensor(test_iter, vocab, tokenizer), batch_size, device)
    return train_data, val_data, test_data, vocab

def get_wikitext2_data(batch_size: int, device: str, vocab_size: int = 10000):
    """Downloads, processes, and batches the WikiText2 dataset."""
    print("Fetching WikiText-2 dataset...")
    try:
        train_iter, val_iter, test_iter = WikiText2()
    except Exception as e:
        print(f"Failed to download WikiText2: {e}")
        dummy_text = ["hello world this is a test"] * 2000
        train_iter, val_iter, test_iter = (dummy_text, dummy_text[:200], dummy_text[:200])

    tokenizer = get_tokenizer('basic_english')
    vocab = build_vocab_from_iterator(map(tokenizer, train_iter), specials=['<unk>'], max_tokens=vocab_size)
    vocab.set_default_index(vocab['<unk>'])

    train_data = batchify(get_data_tensor(train_iter, vocab, tokenizer), batch_size, device)
    val_data = batchify(get_data_tensor(val_iter, vocab, tokenizer), batch_size, device)
    test_data = batchify(get_data_tensor(test_iter, vocab, tokenizer), batch_size, device)
    return train_data, val_data, test_data, vocab

def get_lm_data(dataset_name: str, batch_size: int, device: str, vocab_size: int = 10000):
    """Factory function to get a language modeling dataset."""
    if dataset_name.lower() == 'penn_treebank':
        return get_penn_treebank_data(batch_size, device, vocab_size)
    elif dataset_name.lower() == 'wikitext2':
        return get_wikitext2_data(batch_size, device, vocab_size)
    else:
        raise ValueError(f"Unknown language modeling dataset: {dataset_name}")

def get_batch(source: torch.Tensor, i: int, bptt: int):
    """Gets a batch for language modeling."""
    seq_len = min(bptt, len(source) - 1 - i)
    data = source[i:i+seq_len]
    target = source[i+1:i+1+seq_len].reshape(-1)
    return data, target

# --- Classification Data Functions ---

def collate_batch_imdb(batch, vocab, tokenizer, device):
    """Collate function for IMDB classification task."""
    label_list, text_list = [], []
    for (_label, _text) in batch:
        # IMDB labels are 1 (neg) and 2 (pos). Convert to 0 and 1 for BCEWithLogitsLoss.
        label_list.append(float(_label == 2))
        processed_text = torch.tensor(vocab(tokenizer(_text)), dtype=torch.int64)
        text_list.append(processed_text)

    labels = torch.tensor(label_list, dtype=torch.float32)
    padded_texts = nn.utils.rnn.pad_sequence(text_list, batch_first=True, padding_value=vocab['<pad>'])
    return padded_texts.to(device), labels.to(device)

def get_imdb_data(batch_size: int, device: str, vocab_size: int = 10000):
    """Downloads, processes, and prepares the IMDB dataset for classification."""
    print("Fetching IMDB dataset...")
    try:
        train_iter = list(IMDB(split='train'))
        test_iter = list(IMDB(split='test'))
    except Exception as e:
        print(f"Failed to download IMDB: {e}")
        dummy_train = [(1, "this movie was bad")] * 100 + [(2, "this movie was great")] * 100
        dummy_test = [(1, "i did not like it")] * 50 + [(2, "i loved it")] * 50
        train_iter, test_iter = dummy_train, dummy_test

    tokenizer = get_tokenizer('basic_english')

    print("Building vocabulary for IMDB...")
    vocab = build_vocab_from_iterator(map(lambda x: tokenizer(x[1]), train_iter), specials=['<unk>', '<pad>'], max_tokens=vocab_size)
    vocab.set_default_index(vocab['<unk>'])

    collate_fn = partial(collate_batch_imdb, vocab=vocab, tokenizer=tokenizer, device=device)

    train_dataloader = DataLoader(train_iter, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_iter, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_dataloader, test_dataloader, vocab


if __name__ == '__main__':
    device = "cpu"
    bptt = 35

    print("--- Testing Penn Treebank (LM) ---")
    train_data_ptb, _, _, vocab_ptb = get_lm_data('penn_treebank', batch_size=20, device=device, vocab_size=1000)
    print(f"Vocab size: {len(vocab_ptb)}")
    print(f"Train data shape: {train_data_ptb.shape}")

    print("\n--- Testing WikiText-2 (LM) ---")
    train_data_wt2, _, _, vocab_wt2 = get_lm_data('wikitext2', batch_size=20, device=device, vocab_size=1000)
    print(f"Vocab size: {len(vocab_wt2)}")
    print(f"Train data shape: {train_data_wt2.shape}")

    print("\n--- Testing IMDB (Classification) ---")
    train_dl, test_dl, vocab_imdb = get_imdb_data(batch_size=4, device=device, vocab_size=1000)
    print(f"Vocab size: {len(vocab_imdb)}")
    for texts, labels in train_dl:
        print(f"Batch texts shape: {texts.shape}") # [batch_size, seq_len]
        print(f"Batch labels shape: {labels.shape}") # [batch_size]
        print(f"Sample labels: {labels}")
        break
