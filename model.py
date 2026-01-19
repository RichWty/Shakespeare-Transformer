import torch
import torch.nn as nn
import math

class SinusoidalPositionalEmbedding(nn.Module):
    """
    Rule : Use sinusoidal embeddings
    """
    def __init__(self, d_model, max_len = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype = torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.) /d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe= pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class ManualLayerNorm(nn.Module):
    """
    Rule: Reimplement the layer norm operation
    Formula: y = (x - mean) / sqrt(var +eps) * gamma + beta
    """
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        return x_norm * self.gamma + self.beta
    
class FeedForward(nn.Module):
    """
    Rule: Simple feedforward network with 2 layers.
    Intermediate size should be larger than input size
    """
    def __init__(self, d_model, d_ff, dropout=.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)

class ManualMultiHeadAttention(nn.Module):
    """
    Implementation of Multi-Head Attention from scratch, following Vaswani et al. (2017).
    We manually handle the split of Q, K, V heads and the scaled dot-product attention
    instead of using torch.nn.MultiheadAttention.
    """
    def __init__(self, d_model, num_heads, dropout=.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model needs to be a multiple of num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_q = nn.Parameter(torch.Tensor(d_model, d_model))
        self.W_k = nn.Parameter(torch.Tensor(d_model, d_model))
        self.W_v = nn.Parameter(torch.Tensor(d_model, d_model))
        self.W_o = nn.Parameter(torch.Tensor(d_model, d_model))

        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        # Manual projection Q, K, V
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        # Splitting heads
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)

        # Compute the attention score
        # Formula: softmax(QK^T / sqrt(d_k))V
        attn_scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal Masking
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()
        attn_scores = attn_scores.masked_fill(~causal_mask, float('-inf'))

        # Softmax & Attention
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Value aggregation
        out = attn_weights @ V

        # Heads Re-assembly
        out = out.transpose(1,2).contiguous().view(batch_size, seq_len, self.d_model)

        return out @ self.W_o

class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=.1):
        super().__init__()

        self.ln1 = ManualLayerNorm(d_model)
        self.attn = ManualMultiHeadAttention(d_model, num_heads, dropout)
        self.ln2 = ManualLayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        norm_x = self.ln1(x)

        attn_out = self.attn(norm_x)
        x = x + attn_out

        norm_x = self.ln2(x)
        ffn_out = self.ffn(norm_x)
        x = x + ffn_out

        return x

class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_context, dropout=.1):
        super().__init__()
        self.max_context = max_context
         
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = SinusoidalPositionalEmbedding(d_model, max_context)
        self.dropout = nn.Dropout(dropout)

        # Staking transformer blocks
        self.blocks = nn.ModuleList([
            TransformerDecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Layer final norm
        self.ln_f = ManualLayerNorm(d_model)

        # Prediction head
        self.lm_head = nn.Linear(d_model, vocab_size)
    
    def forward(self, idx):
        batch_size, seq_len = idx.shape

        assert seq_len <= self.max_context, f'Sentence too long ({seq_len} > {self.max_context})'

        # Embeddings
        tok_emb = self.token_embedding(idx)
        x = self.position_embedding(tok_emb)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits