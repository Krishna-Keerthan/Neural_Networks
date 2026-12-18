import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ==================================================
# 1. LOAD DATA AND BUILD VOCABULARY
# ==================================================

with open("makemore/names.txt") as names:
    words = names.read().splitlines()

chars = sorted(list(set("".join(words))))

stoi = {s: i for i, s in enumerate(chars, start=1)}
stoi["."] = 0

itos = {i: s for s, i in stoi.items()}

num_features = len(stoi)

print("Number of names:", len(words))
print("Vocabulary size:", num_features)


# ==================================================
# 2. TRAIN / VALIDATION / TEST SPLIT
# ==================================================

split_generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(words),
    generator=split_generator
)

n_train = int(0.8 * len(words))
n_val = int(0.1 * len(words))

train_words = [words[i] for i in indices[:n_train]]

val_words = [
    words[i]
    for i in indices[n_train:n_train + n_val]
]

test_words = [
    words[i]
    for i in indices[n_train + n_val:]
]


# ==================================================
# 3. BUILD DATASET
# ==================================================

block_size = 5

def build_dataset(words, block_size):

    X, Y = [], []

    for word in words:

        context = [0] * block_size

        for ch in word + ".":

            ix = stoi[ch]

            X.append(context)
            Y.append(ix)

            context = context[1:] + [ix]

    X = torch.tensor(X, dtype=torch.long)
    Y = torch.tensor(Y, dtype=torch.long)

    return X, Y


x_train, y_train = build_dataset(train_words, block_size)
x_val, y_val = build_dataset(val_words, block_size)
x_test, y_test = build_dataset(test_words, block_size)

print("\nDataset shapes:")
print("Training:", x_train.shape, y_train.shape)
print("Validation:", x_val.shape, y_val.shape)
print("Testing:", x_test.shape, y_test.shape)


# ==================================================
# 4. HYPERPARAMETERS
# ==================================================

emb_size = 10
hidden_layers = 200

batch_size = 128
epochs = 20000

eps = 1e-5
momentum = 0.001


# ==================================================
# 5. PARAMETER INITIALIZATION
# ==================================================

g = torch.Generator().manual_seed(2147483647)

C = torch.randn(
    (num_features, emb_size),
    generator=g
)

fan_in = emb_size * block_size

w1 = torch.randn(
    (fan_in, hidden_layers),
    generator=g
) * (5 / 3) / (fan_in ** 0.5)

b1 = torch.zeros(hidden_layers)

w2 = torch.randn(
    (hidden_layers, num_features),
    generator=g
) * 0.01

b2 = torch.zeros(num_features)


# ==================================================
# 6. BATCH NORMALIZATION PARAMETERS
# ==================================================

# Learnable parameters
bngain = torch.ones((1, hidden_layers))
bnbias = torch.zeros((1, hidden_layers))

# Running statistics
running_bnmean = torch.zeros((1, hidden_layers))
running_bnvar = torch.ones((1, hidden_layers))


# ==================================================
# 7. COLLECT TRAINABLE PARAMETERS
# ==================================================

parameters = [
    C,
    w1,
    b1,
    bngain,
    bnbias,
    w2,
    b2
]

for p in parameters:
    p.requires_grad = True

print("\nTotal parameters:",
      sum(p.nelement() for p in parameters))


# ==================================================
# 8. EVALUATION FUNCTION
# ==================================================

@torch.no_grad()
def evaluate(X, Y):

    # Embedding lookup
    emb = C[X]

    # Flatten embeddings
    embcat = emb.view(emb.shape[0], -1)

    # Linear layer
    hpreact = embcat @ w1 + b1

    # Batch Normalization using running statistics
    hpreact = (
        (hpreact - running_bnmean) /
        torch.sqrt(running_bnvar + eps)
    )

    hpreact = bngain * hpreact + bnbias

    # Activation
    h = torch.tanh(hpreact)

    # Output layer
    logits = h @ w2 + b2

    # Cross entropy
    loss = F.cross_entropy(logits, Y)

    return loss.item()


# ==================================================
# 9. TRAINING
# ==================================================

train_loss_history = []
val_loss_history = []

for i in range(epochs):

    # ----------------------------------------------
    # MINI-BATCH SELECTION
    # ----------------------------------------------

    ix = torch.randint(
        0,
        x_train.shape[0],
        (batch_size,),
        generator=g
    )

    X_batch = x_train[ix]
    Y_batch = y_train[ix]


    # ----------------------------------------------
    # FORWARD PASS
    # ----------------------------------------------

    # Embedding lookup
    emb = C[X_batch]

    # Flatten
    embcat = emb.view(batch_size, -1)

    # Linear layer before activation
    hpreact = embcat @ w1 + b1


    # ----------------------------------------------
    # BATCH NORMALIZATION
    # ----------------------------------------------

    # Mini-batch mean
    hpmean = hpreact.mean(
        0,
        keepdim=True
    )

    # Mini-batch variance
    hpvar = hpreact.var(
        0,
        keepdim=True,
        unbiased=False
    )

    # Normalize
    hpreact = (
        (hpreact - hpmean) /
        torch.sqrt(hpvar + eps)
    )

    # Scale and shift
    hpreact = bngain * hpreact + bnbias


    # ----------------------------------------------
    # ACTIVATION
    # ----------------------------------------------

    h = torch.tanh(hpreact)


    # ----------------------------------------------
    # OUTPUT LAYER
    # ----------------------------------------------

    logits = h @ w2 + b2


    # ----------------------------------------------
    # LOSS
    # ----------------------------------------------

    loss = F.cross_entropy(logits, Y_batch)


    # ----------------------------------------------
    # UPDATE RUNNING STATISTICS
    # ----------------------------------------------

    with torch.no_grad():

        running_bnmean = (
            (1 - momentum) * running_bnmean
            + momentum * hpmean
        )

        running_bnvar = (
            (1 - momentum) * running_bnvar
            + momentum * hpvar
        )


    # ----------------------------------------------
    # BACKWARD PASS
    # ----------------------------------------------

    for p in parameters:
        p.grad = None

    loss.backward()


    # ----------------------------------------------
    # GRADIENT DESCENT
    # ----------------------------------------------

    lr = 0.1 if i < 10000 else 0.01

    with torch.no_grad():

        for p in parameters:
            p -= lr * p.grad


    # ----------------------------------------------
    # STORE TRAINING LOSS
    # ----------------------------------------------

    train_loss_history.append(loss.item())


    # ----------------------------------------------
    # EVALUATION EVERY 1000 STEPS
    # ----------------------------------------------

    if (i + 1) % 1000 == 0:

        train_eval = evaluate(x_train, y_train)
        val_eval = evaluate(x_val, y_val)

        val_loss_history.append(val_eval)

        print(
            f"Step {i+1:5d}/{epochs} | "
            f"Train: {train_eval:.4f} | "
            f"Validation: {val_eval:.4f}"
        )


# ==================================================
# 10. FINAL EVALUATION
# ==================================================

final_train_loss = evaluate(x_train, y_train)
final_val_loss = evaluate(x_val, y_val)

# Evaluate test set only after training is complete
final_test_loss = evaluate(x_test, y_test)

print("\nFinal Results")
print("--------------------------------")
print(f"Training loss:   {final_train_loss:.4f}")
print(f"Validation loss: {final_val_loss:.4f}")
print(f"Test loss:       {final_test_loss:.4f}")


# ==================================================
# 11. PLOT LOSSES
# ==================================================

plt.figure(figsize=(12, 5))

# Mini-batch training loss
plt.plot(
    train_loss_history,
    label="Mini-batch Training Loss",
    alpha=0.4
)

# Validation loss
val_steps = list(range(1000, epochs + 1, 1000))

plt.plot(
    val_steps,
    val_loss_history,
    label="Validation Loss",
    linewidth=2
)

plt.xlabel("Training Steps")
plt.ylabel("Loss")

plt.title("Makemore - Training with Batch Normalization")

plt.legend()
plt.grid(True)
plt.show()