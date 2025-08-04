import torch
import requests
import os
import re
from collections import Counter, OrderedDict

class Vocab:
    def __init__(self, counter, max_size=10000, specials=['<unk>']):
        self.specials = specials
        self.word2idx = {word: i for i, word in enumerate(specials)}
        for i, (word, _) in enumerate(counter.most_common(max_size - len(specials))):
            self.word2idx[word] = i + len(specials)
        self.unk_idx = self.word2idx['<unk>']
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def __len__(self):
        return len(self.word2idx)

    def __call__(self, tokens):
        return [self.word2idx.get(token, self.unk_idx) for token in tokens]

def basic_english_tokenizer(line):
    line = re.sub(r'[^a-zA-Z0-9\s]', ' ', line)
    return line.lower().split()

def download_file(url, filename):
    """Download a file if it doesn't exist."""
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(response.text)
        except requests.exceptions.RequestException as e:
            print(f"Failed to download {url}: {e}")
            raise

def read_data(filename, tokenizer):
    """Read data from a file and tokenize it."""
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            yield tokenizer(line)

def get_data_tensor(filepath, vocab, tokenizer):
    """Tokenizes and numericalizes the dataset into a single tensor."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() == '':
                continue
            data.extend(vocab(tokenizer(line)))
    return torch.tensor(data, dtype=torch.long)

def batchify(data: torch.Tensor, bsz: int, device: str):
    """
    Arranges the data into bsz separate sequences, removing extra elements.
    """
    seq_len = data.size(0) // bsz
    data = data[:seq_len * bsz]
    data = data.view(bsz, seq_len).t().contiguous()
    return data.to(device)

def get_ptb_data(batch_size: int, device: str, vocab_size: int = 10000):
    """
    Downloads, processes, and batches the PennTreebank dataset from raw text files.
    """
    base_url = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/"
    train_file, val_file, test_file = "ptb.train.txt", "ptb.valid.txt", "ptb.test.txt"

    os.makedirs("data", exist_ok=True)

    train_path = os.path.join("data", train_file)
    val_path = os.path.join("data", val_file)
    test_path = os.path.join("data", test_file)

    print("Fetching Penn Treebank dataset...")
    download_file(base_url + train_file, train_path)
    download_file(base_url + val_file, val_path)
    download_file(base_url + test_file, test_path)

    tokenizer = basic_english_tokenizer

    print("Building vocabulary...")
    counter = Counter()
    for tokens in read_data(train_path, tokenizer):
        counter.update(tokens)
    vocab = Vocab(counter, max_size=vocab_size)

    train_data = get_data_tensor(train_path, vocab, tokenizer)
    val_data = get_data_tensor(val_path, vocab, tokenizer)
    test_data = get_data_tensor(test_path, vocab, tokenizer)

    train_data = batchify(train_data, batch_size, device)
    val_data = batchify(val_data, batch_size, device)
    test_data = batchify(test_data, batch_size, device)

    return train_data, val_data, test_data, vocab

def get_batch(source: torch.Tensor, i: int, bptt: int):
    """
    Args:
        source: Tensor, shape [full_seq_len, batch_size]
        i: int, index
    Returns:
        tuple (data, target)
    """
    seq_len = min(bptt, len(source) - 1 - i)
    data = source[i:i+seq_len]
    target = source[i+1:i+1+seq_len].reshape(-1)
    return data, target

from torch.utils.data import DataLoader
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator, GloVe
import random
from datasets import load_dataset
import torch.nn as nn

def get_classification_data(dataset_name, batch_size, device, vocab_size=25000, max_len=256):
    """
    Downloads, processes, and batches a classification dataset (IMDB or AG_NEWS)
    using the Hugging Face datasets library.
    """
    tokenizer = get_tokenizer('basic_english')

    if dataset_name.lower() == 'imdb':
        dataset = load_dataset('imdb')
        num_classes = 2
        text_field = 'text'
        label_field = 'label'
    elif dataset_name.lower() == 'ag_news':
        dataset = load_dataset('ag_news')
        num_classes = 4
        text_field = 'text'
        label_field = 'label'
    else:
        raise ValueError("Unsupported dataset: please choose 'imdb' or 'ag_news'")

    # Split the original training set into a new training set and a validation set
    train_val_split = dataset['train'].train_test_split(test_size=0.2, seed=42, stratify_by_column=label_field)
    train_dataset = train_val_split['train']
    val_dataset = train_val_split['test']
    test_dataset = dataset['test']


    def yield_tokens(data_iter):
        for example in data_iter:
            yield tokenizer(example[text_field])

    # Build vocab from the training set
    vocab = build_vocab_from_iterator(yield_tokens(train_dataset), specials=['<unk>', '<pad>'], max_tokens=vocab_size)
    vocab.set_default_index(vocab['<unk>'])

    text_pipeline = lambda x: vocab(tokenizer(x))

    def collate_batch(batch):
        labels, texts = [], []
        for item in batch:
            labels.append(item[label_field])
            processed_text = torch.tensor(text_pipeline(item[text_field]), dtype=torch.long)
            texts.append(processed_text)

        labels = torch.tensor(labels, dtype=torch.long)
        padded_texts = nn.utils.rnn.pad_sequence(texts, padding_value=vocab['<pad>'], batch_first=True)

        # Truncate to max_len
        padded_texts = padded_texts[:, :max_len]

        return labels.to(device), padded_texts.to(device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

    return train_loader, val_loader, test_loader, vocab, num_classes


def load_glove_embeddings(vocab, embedding_dim=300):
    """
    Loads GloVe embeddings for the words in the vocabulary.
    """
    print(f"Loading GloVe {embedding_dim}d embeddings...")
    glove = GloVe(name='6B', dim=embedding_dim)

    emb_matrix = torch.zeros(len(vocab), embedding_dim)
    for word, idx in vocab.word2idx.items():
        if word in glove.stoi:
            emb_matrix[idx] = glove.vectors[glove.stoi[word]]
        else:
            # Random initialization for OOV words
            emb_matrix[idx] = torch.randn(embedding_dim)

    return emb_matrix

def get_squad_data(tokenizer, batch_size=16):
    """
    Downloads and processes the SQuAD dataset for Question Answering.
    Returns the train/val loaders and the raw validation dataset for evaluation.
    """
    dataset = load_dataset("squad")
    raw_val_dataset = dataset["validation"]

    def preprocess_function(examples):
        questions = [q.strip() for q in examples["question"]]
        inputs = tokenizer(
            questions,
            examples["context"],
            max_length=384,
            truncation="only_second",
            return_offsets_mapping=True,
            padding="max_length",
        )

        offset_mapping = inputs.pop("offset_mapping")
        answers = examples["answers"]
        start_positions = []
        end_positions = []

        for i, offset in enumerate(offset_mapping):
            answer = answers[i]
            if len(answer["answer_start"]) == 0:
                start_positions.append(0)
                end_positions.append(0)
                continue

            start_char = answer["answer_start"][0]
            end_char = start_char + len(answer["text"][0])
            sequence_ids = inputs.sequence_ids(i)

            # Find the start and end of the context
            idx = 0
            while sequence_ids[idx] != 1:
                idx += 1
            context_start = idx
            while sequence_ids[idx] == 1:
                idx += 1
            context_end = idx - 1

            # If the answer is not fully inside the context, label it (0, 0)
            if offset[context_start][0] > end_char or offset[context_end][1] < start_char:
                start_positions.append(0)
                end_positions.append(0)
            else:
                # Otherwise it's the start and end token positions
                idx = context_start
                while idx <= context_end and offset[idx][0] <= start_char:
                    idx += 1
                start_positions.append(idx - 1)

                idx = context_end
                while idx >= context_start and offset[idx][1] >= end_char:
                    idx -= 1
                end_positions.append(idx + 1)

        inputs["start_positions"] = start_positions
        inputs["end_positions"] = end_positions
        return inputs

    processed_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    train_dataset = processed_datasets["train"]
    val_dataset = processed_datasets["validation"]

    train_dataset.set_format(type="torch")
    val_dataset.set_format(type="torch")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, raw_val_dataset

if __name__ == '__main__':
    # Test PTB data loader
    device = "cpu"
    bptt = 35
    train_data, _, _, vocab_ptb = get_ptb_data(batch_size=20, device=device, vocab_size=1000)
    print(f"PTB Vocab size: {len(vocab_ptb)}")
    print(f"PTB Train data shape: {train_data.shape}")
    data, targets = get_batch(train_data, 0, bptt)
    print(f"PTB First batch data shape: {data.shape}")
    print(f"PTB First batch target shape: {targets.shape}")

    # Test Classification data loader
    print("\n" + "="*20)
    print("Testing Classification Data Loader (IMDB)")
    train_loader_imdb, _, _, vocab_imdb, num_classes_imdb = get_classification_data('imdb', 32, device)
    print(f"IMDB Vocab size: {len(vocab_imdb)}")
    print(f"IMDB Num classes: {num_classes_imdb}")
    labels, texts = next(iter(train_loader_imdb))
    print(f"IMDB batch shape: labels={labels.shape}, texts={texts.shape}")
