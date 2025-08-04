import torch
import torch.nn as nn
import math

class LearnedEncodingModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, nhead: int, nlayers: int, nhid: int, dropout: float = 0.5):
        super(LearnedEncodingModel, self).__init__()
        self.model_type = 'Transformer'
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout)
        encoder_layers = nn.TransformerEncoderLayer(embedding_dim, nhead, nhid, dropout, batch_first=False)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, nlayers)
        self.encoder = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim
        self.decoder = nn.Linear(embedding_dim, vocab_size)
        self.init_weights()

    def init_weights(self) -> None:
        initrange = 0.1
        self.encoder.weight.data.uniform_(-initrange, initrange)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        src = self.encoder(src) * math.sqrt(self.embedding_dim)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, src_mask)
        output = self.decoder(output)
        return output


# ------------------- NER Models -------------------

class BaseNERModel(nn.Module):
    def __init__(self, embedding_layer: nn.Module, hidden_dim: int, num_tags: int, dropout: float = 0.5):
        super(BaseNERModel, self).__init__()
        self.embedding = embedding_layer
        self.lstm = nn.LSTM(embedding_layer.embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_tags)

    def forward(self, x):
        embedded = self.embedding(x)

        lengths = (x != 0).sum(dim=1).cpu()
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)

        packed_output, _ = self.lstm(packed_embedded)

        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

        output = self.dropout(output)
        logits = self.fc(output)
        return logits

class LearnedEncodingNERModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_tags, dropout=0.5):
        super().__init__()
        embedding_layer = nn.Embedding(vocab_size, embedding_dim)
        self.model = BaseNERModel(embedding_layer, hidden_dim, num_tags, dropout)

    def forward(self, x):
        return self.model(x)

    def get_embedding_matrix(self):
        return self.model.embedding.weight.detach()

class FullEmbeddingNERModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_tags, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.model = BaseNERModel(self.embedding, hidden_dim, num_tags, dropout)

    def forward(self, x):
        return self.model(x)

    def get_embedding_matrix(self):
        return self.embedding.weight.detach()

class PrecompressedNERModel(nn.Module):
    def __init__(self, compressed_embeddings, hidden_dim, num_tags, dropout=0.5):
        super().__init__()
        vocab_size, embedding_dim = compressed_embeddings.shape
        embedding_layer = nn.Embedding(vocab_size, embedding_dim)
        embedding_layer.weight = nn.Parameter(compressed_embeddings, requires_grad=False)
        self.model = BaseNERModel(embedding_layer, hidden_dim, num_tags, dropout)

    def forward(self, x):
        return self.model(x)


# ------------------- Classification Models -------------------

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_output):
        # lstm_output shape: (batch_size, seq_len, hidden_dim)
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        # context_vector shape: (batch_size, hidden_dim)
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)
        return context_vector


class BaseClassificationModel(nn.Module):
    def __init__(self, embedding_layer: nn.Module, hidden_dim: int, num_classes: int, dropout: float = 0.5):
        super(BaseClassificationModel, self).__init__()
        self.embedding = embedding_layer
        self.lstm = nn.LSTM(embedding_layer.embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = Attention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        # Get lengths of non-padded sequences
        lengths = (x != 0).sum(dim=1).cpu()
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)

        packed_output, (hidden, cell) = self.lstm(packed_embedded)

        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

        attn_output = self.attention(output)
        drop_output = self.dropout(attn_output)

        return self.fc(drop_output)


class LearnedEncodingClassificationModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, dropout=0.5):
        super().__init__()
        embedding_layer = nn.Embedding(vocab_size, embedding_dim)
        self.model = BaseClassificationModel(embedding_layer, hidden_dim, num_classes, dropout)

    def forward(self, x):
        return self.model(x)

    def get_embedding_matrix(self):
        return self.model.embedding.weight.detach()

class FullEmbeddingClassificationModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.model = BaseClassificationModel(self.embedding, hidden_dim, num_classes, dropout)

    def forward(self, x):
        return self.model(x)

    def get_embedding_matrix(self):
        return self.embedding.weight.detach()


class PrecompressedClassificationModel(nn.Module):
    def __init__(self, compressed_embeddings, hidden_dim, num_classes, dropout=0.5):
        super().__init__()
        self.compressed_embeddings = compressed_embeddings
        vocab_size, embedding_dim = compressed_embeddings.shape
        embedding_layer = nn.Embedding(vocab_size, embedding_dim)
        embedding_layer.weight = nn.Parameter(self.compressed_embeddings, requires_grad=False)
        self.model = BaseClassificationModel(embedding_layer, hidden_dim, num_classes, dropout)

    def forward(self, x):
        return self.model(x)

    def get_embedding_matrix(self):
        return self.compressed_embeddings.detach()


class RandomBaselineModel(nn.Module):
    def __init__(self, vocab_size: int, compressed_embedding_dim: int,
                 nhead: int, nlayers: int, nhid: int, dropout: float = 0.5):
        super(RandomBaselineModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, compressed_embedding_dim)
        for param in self.embedding.parameters():
            param.requires_grad = False

        self.pos_encoder = PositionalEncoding(compressed_embedding_dim, dropout)
        encoder_layers = nn.TransformerEncoderLayer(compressed_embedding_dim, nhead, nhid, dropout, batch_first=False)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, nlayers)
        self.embedding_dim = compressed_embedding_dim
        self.decoder = nn.Linear(compressed_embedding_dim, vocab_size)
        self.init_weights()

    def init_weights(self) -> None:
        initrange = 0.1
        # The embedding layer is random and frozen, so no need to initialize it here.
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        with torch.no_grad():
            src_compressed = self.embedding(src)
        src = src_compressed * math.sqrt(self.embedding_dim)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, src_mask)
        output = self.decoder(output)
        return output


class PCABaselineModel(nn.Module):
    def __init__(self, vocab_size: int, original_embedding_dim: int, compressed_embedding_dim: int,
                 nhead: int, nlayers: int, nhid: int, dropout: float = 0.5):
        super(PCABaselineModel, self).__init__()
        self.full_embedding = nn.Embedding(vocab_size, original_embedding_dim)

        # PCA components will be handled by the training script
        # For now, this is a placeholder for the projection
        self.pca_projection = nn.Linear(original_embedding_dim, compressed_embedding_dim, bias=False)
        for param in self.pca_projection.parameters():
            param.requires_grad = False

        self.pos_encoder = PositionalEncoding(compressed_embedding_dim, dropout)
        encoder_layers = nn.TransformerEncoderLayer(compressed_embedding_dim, nhead, nhid, dropout, batch_first=False)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, nlayers)
        self.embedding_dim = compressed_embedding_dim
        self.decoder = nn.Linear(compressed_embedding_dim, vocab_size)
        self.init_weights()

    def init_weights(self) -> None:
        initrange = 0.1
        self.full_embedding.weight.data.uniform_(-initrange, initrange)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        src_full_emb = self.full_embedding(src)
        with torch.no_grad():
            src_compressed = self.pca_projection(src_full_emb)
        src = src_compressed * math.sqrt(self.embedding_dim)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, src_mask)
        output = self.decoder(output)
        return output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is [seq_len, batch_size, embedding_dim]
        x = x + self.pe[:x.size(0)].unsqueeze(1)
        return self.dropout(x)

class Autoencoder(nn.Module):
    def __init__(self, original_dim: int, compressed_dim: int):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(nn.Linear(original_dim, compressed_dim))
        self.decoder = nn.Sequential(nn.Linear(compressed_dim, original_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.decoder(x)
        return x

class AutoencoderBaselineModel(nn.Module):
    def __init__(self, vocab_size: int, original_embedding_dim: int, compressed_embedding_dim: int,
                 nhead: int, nlayers: int, nhid: int, autoencoder: Autoencoder, dropout: float = 0.5):
        super(AutoencoderBaselineModel, self).__init__()
        self.full_embedding = nn.Embedding(vocab_size, original_embedding_dim)
        self.autoencoder_encoder = autoencoder.encoder
        for param in self.autoencoder_encoder.parameters():
            param.requires_grad = False
        self.pos_encoder = PositionalEncoding(compressed_embedding_dim, dropout)
        encoder_layers = nn.TransformerEncoderLayer(compressed_embedding_dim, nhead, nhid, dropout, batch_first=False)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, nlayers)
        self.embedding_dim = compressed_embedding_dim
        self.decoder = nn.Linear(compressed_embedding_dim, vocab_size)
        self.init_weights()

    def init_weights(self) -> None:
        initrange = 0.1
        self.full_embedding.weight.data.uniform_(-initrange, initrange)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        src_full_emb = self.full_embedding(src)
        with torch.no_grad():
            src_compressed = self.autoencoder_encoder(src_full_emb)
        src = src_compressed * math.sqrt(self.embedding_dim)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, src_mask)
        output = self.decoder(output)
        return output
