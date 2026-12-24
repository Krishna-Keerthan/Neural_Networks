from typing import Any

import torch
import torch.nn.functional as F
import torch.nn as nn
import fitz
import pymupdf


# Get TEXT from novel
# doc = fitz.open('')

# novel_text = []

# for page in doc:
#     text = page.get_text('text')
#     novel_text.append(text)

# novel_text = "".join(novel_text)

with open('D:/VS_CODE/Neural_Networks/GPT/input.txt', encoding='utf-8') as f:
    TEXT = f.read()

chars = sorted(list(set(TEXT)))


# Generator value
torch.manual_seed(15484118629423)


# Hyperparamaters
vocab_size = len(chars)                 # Number of unique tokens
block_size = 128                         # Maximum context length (characters per sequence)
batch_size = 16                         # Number of sequences processed in parallel
n_dimensions = 192                       # Dimensions for embeddings (token + postions)
epochs = 5000
weight_decay = 0.01
dropout = 0.2
num_block_layers = 3
num_heads = 6
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Simple Encoder and Decoder
stoi = {s:i for i, s in enumerate(chars)}
itos = {i:s for i, s in enumerate(chars)}

encode = lambda  s: [stoi[c] for c in s]
decode = lambda  l: "".join([itos[i] for i in l])


# Encode acquired TEXT
data = torch.tensor(encode(TEXT), dtype=torch.long)


# Dataset Preprocessing
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x , y


# Self Attention
class Head(nn.Module):
    def __init__(self, n_dimensions, head_size) -> None:
        super().__init__()
        self.query = nn.Linear(n_dimensions, head_size)
        self.key   = nn.Linear(n_dimensions, head_size)
        self.value = nn.Linear(n_dimensions, head_size)
        self.register_buffer("tril", torch.tril(torch.ones((block_size, block_size))))

    def forward(self, X):
        B, T, C = X.shape
        query = self.query(X)
        key = self.key(X)
        value = self.value(X)

        wei = query @ key.transpose(-2,-1)
        wei *= (key.shape[-1]**-0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)

        out = wei @ value
        return out


# Multi Head Self Attention
class MulitHeadAttention(nn.Module):
    def __init__(self, num_heads, n_dimensions ) -> None:
        super().__init__()

        assert n_dimensions % num_heads == 0

        head_size = n_dimensions // num_heads
    
        self.heads = nn.ModuleList([Head(n_dimensions, head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_dimensions, n_dimensions)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X):
        out =  torch.cat([h(X) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, n_dimensions) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_dimensions, 4*n_dimensions),
            nn.ReLU(),
            nn.Linear(4*n_dimensions, n_dimensions),
            nn.Dropout(dropout)
        )

    def forward(self, X):
        return self.net(X)


class Block(nn.Module):
    def __init__(self, n_dimensions, num_heads) -> None:
        super().__init__()
        self.sa = MulitHeadAttention(num_heads, n_dimensions)
        self.ffwd = FeedForward(n_dimensions)
        self.ln1 = nn.LayerNorm(n_dimensions)
        self.ln2 = nn.LayerNorm(n_dimensions)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# Bigram Model
class CharacterLevelSelfAttentionLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, n_dimensions)
        self.position_embed = nn.Embedding(block_size, n_dimensions)
        self.blocks = nn.Sequential(*[Block(n_dimensions, num_heads) for _ in range(num_block_layers)])
        self.layer_norm = nn.LayerNorm(n_dimensions)
        self.lm_head = nn.Linear(n_dimensions, vocab_size)


    def forward(self, input, target=None):
        B, T = input.shape
        position = torch.arange(T,device=input.device)

        tokens = self.token_embed(input)
        postions = self.position_embed(position)
        x = tokens + postions
        x = self.blocks(x)
        x = self.layer_norm(x)
        logits = self.lm_head(x)

        loss = None

        if target is not None:
            B, T, C = logits.shape
            flat_logits = logits.view(B*T, C)
            flat_target = target.view(B*T)
            loss = F.cross_entropy(flat_logits, flat_target)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=1)

            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)
            
        return idx


model = CharacterLevelSelfAttentionLanguageModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=weight_decay)


for steps in range(epochs):
    xb, yb = get_batch('train')

    xb, yb = xb.to(device), yb.to(device)

    optimizer.zero_grad()

    _, loss = model.forward(xb, yb)

    loss.backward()

    optimizer.step()

    if steps % 1000 == 0:
        print(f"Steps: {steps} :: Loss : {loss.item():.4f}")


@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for split in ['train', 'val']:
        losses = []

        for _ in range(100):
            xb, yb = get_batch(split)
            xb, yb = xb.to(device), yb.to(device)
            _, loss = model(xb, yb)
            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()
    return results


print("Validation loss: ", estimate_loss())


model.eval()
idx = torch.zeros((1,1), dtype=torch.long, device=device)
matrix = model.generate(idx, max_new_tokens=500)[0]
result = decode(matrix.tolist())
print("Result: ", result)
