from typing import Any

import torch
import torch.nn.functional as F
import torch.nn as nn
import fitz



# Get TEXT from novel
# doc = fitz.open('')

# novel_text = []

# for page in doc:
#     text = page.get_text('text')
#     novel_text.append(text)

# novel_text = "".join(novel_text)

with open('D:/VS_CODE/Neural_Networks/GPT/input.txt') as f:
    TEXT = f.read()

chars = sorted(list(set(TEXT)))


# Generator value
torch.manual_seed(15484118629423)


# Hyperparamaters
vocab_size = len(chars)                 # Number of unique tokens
block_size = 32                         # How many independent seq will we process in parallel?
batch_size = 16                         # What is the maximize context length for prediction?
n_dimensions = 32                       # Dimensions for embeddings (token + postions)
head_size = 16                          # Heads for the Attention score
epochs = 10000
weight_decay = 0.01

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
    def __init__(self, n_dimensions) -> None:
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
        wei *= (head_size**-0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)

        out = wei @ value
        return out


# Multi Head Self Attention
class MulitHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size ) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])

    def forward(self, X):
        return torch.cat([h(X) for h in self.heads], dim=1)


# Bigram Model
class CharacterLevelSelfAttentionLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, n_dimensions)
        self.position_embed = nn.Embedding(block_size, n_dimensions)
        self.sa_heads = MulitHeadAttention(4, n_dimensions//4)
        self.lm_head = nn.Linear(n_dimensions, vocab_size)


    def forward(self, input, target=None):
        B, T = input.shape
        position = torch.arange(T,device=input.device)

        tokens = self.token_embed(input)
        postions = self.position_embed(position)
        x = tokens + postions
        x = self.sa_heads(x)
        logits = self.lm_head(x)

        if target is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            target = target.view(B*T)
            loss = F.cross_entropy(logits, target)
        else: 
            loss = None
    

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


model = CharacterLevelSelfAttentionLanguageModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=weight_decay)


for steps in range(epochs):
    xb, yb = get_batch('train')

    optimizer.zero_grad()

    _, loss = model.forward(xb, yb)

    loss.backward()

    optimizer.step()

    print(f"Steps: {steps} :: Loss : {loss}")


@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for split in ['train', 'val']:
        losses = []

        for _ in range(100):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()
    return results


print("Validation loss: ", estimate_loss())



idx = torch.zeros((1,1), dtype=torch.long)
matrix = model.generate(idx, max_new_tokens=100)[0]
result = decode(matrix.tolist())
print("Result: ", result)
