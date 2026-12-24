# Character-Level GPT: Shakespeare Text Generation

A GPT-inspired, character-level language model implemented from scratch using **PyTorch**. The model uses a decoder-only Transformer architecture with causal self-attention, multi-head attention, feed-forward networks, residual connections, and layer normalization to learn patterns from Shakespeare's works and generate Shakespeare-style text.

## Project Overview

This project explores the fundamental concepts behind GPT-style language models by implementing a Transformer-based autoregressive language model without relying on pretrained language models.

The model learns to predict the next character based on previously observed characters. It is trained on a Shakespeare text corpus and generates new text using autoregressive sampling.

## Architecture

The model follows a decoder-only Transformer architecture.

**Architecture flow:**

```text
Input Text
    |
Character Tokenization
    |
Token Embeddings + Positional Embeddings
    |
Transformer Block 1
    |
Transformer Block 2
    |
Transformer Block 3
    |
Final Layer Normalization
    |
Linear Language Model Head
    |
Softmax
    |
Next Character Prediction
```

### Transformer Block

Each Transformer block consists of:

1. **Multi-Head Causal Self-Attention**
   - Query, Key, and Value projections.
   - Scaled dot-product attention.
   - Causal masking to prevent access to future characters.
   - Concatenation of multiple attention heads.
   - Output projection.

2. **Feed-Forward Network**
   - Linear layer expanding the embedding dimension by 4x.
   - ReLU activation.
   - Linear layer projecting back to the original dimension.
   - Dropout regularization.

3. **Residual Connections and Layer Normalization**
   - Pre-LayerNorm architecture.
   - Residual connections around attention and feed-forward sublayers.

## Model Configuration

| Parameter | Value |
|---|---:|
| Model architecture | Decoder-only Transformer |
| Tokenization | Character-level |
| Vocabulary size | 65 |
| Embedding dimension | 384 |
| Context length | 256 |
| Transformer blocks | 3 |
| Attention heads | 6 |
| Head dimension | 64 |
| Feed-forward hidden dimension | 1536 |
| Batch size | 64 |
| Dropout | 0.2 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Training steps | 5,000 |
| Total parameters | 5,472,449 |
| Hardware | NVIDIA Tesla T4 |

## Dataset

The model was trained on a Shakespeare text corpus.

| Dataset information | Value |
|---|---:|
| Total characters | 1,115,394 |
| Vocabulary size | 65 |
| Training characters | 1,003,854 |
| Validation characters | 111,540 |
| Training split | 90% |
| Validation split | 10% |

The dataset was divided sequentially into training and validation portions.

Each character was mapped to a unique integer using a custom character-level tokenizer.

## Training Results

The model was trained for 5,000 optimization steps using the AdamW optimizer.

### Training and Validation Loss

| Training Steps | Training Loss | Validation Loss |
|---:|---:|---:|
| 500 | 1.5733 | 1.7517 |
| 1,000 | 1.3487 | 1.5989 |
| 1,500 | 1.2536 | 1.5495 |
| 2,000 | 1.1849 | 1.5461 |
| 2,500 | 1.1333 | 1.5474 |
| 3,000 | 1.0839 | **1.5441** |
| 3,500 | 1.0363 | 1.5628 |
| 4,000 | 0.9911 | 1.6052 |
| 4,500 | 0.9517 | 1.6147 |
| 5,000 | 0.9088 | 1.6384 |

**Best validation loss: 1.5441 at step 3,000.**

The training loss continued decreasing while validation loss began increasing after approximately 3,000 steps, indicating overfitting.

The best model checkpoint was saved separately from the latest training checkpoint.

## Generated Text

The model learned recognizable Shakespeare-like formatting, character names, punctuation, and vocabulary.

Example generated output:

```text
DUKE VINCENTIO:
Protes you, sir; and so your husband.

ISABELLA:
And now, my lord.

DUKE VINCENTIO:
Night, Isabel, my lord.

ISABELLA:
Let me met.

ISABELLA:
He doth us you thanks, a man! I'll tell why you not shall we may.

DUKE VINCENTIO:
Nay, masters, man, at your hap consul, is all apprehense
to Richmondly sent to a mind o' the choens: give
comes a traitor words.
```

The generated output demonstrates that the model has learned local character and word patterns, dialogue structures, and elements of Shakespearean writing. However, long-range coherence and grammatical consistency remain limited.

## Technologies Used

- **Python** – Programming language.
- **PyTorch** – Neural network implementation and training.
- **Google Colab** – Training environment.
- **NVIDIA Tesla T4** – GPU acceleration.
- **Google Drive** – Dataset and checkpoint storage.

## Key Implementation Concepts

This project provided hands-on implementation of:

- Character-level tokenization and numerical encoding.
- Token and positional embeddings.
- Scaled dot-product attention.
- Causal attention masking.
- Multi-head self-attention.
- Position-wise feed-forward networks.
- Residual connections.
- Layer normalization.
- Dropout regularization.
- Cross-entropy loss.
- AdamW optimization.
- Autoregressive text generation.
- Training and validation evaluation.
- Model checkpointing and training recovery.

## Checkpointing and Training Recovery

To handle Google Colab runtime disconnections, the training pipeline includes automatic checkpointing using Google Drive.

The checkpoint stores:

- Model parameters.
- Optimizer state.
- Current training step.
- Best validation loss.
- PyTorch CPU and CUDA random states.
- Python random state.
- Model configuration and vocabulary.

The model automatically resumes from the latest saved checkpoint when the notebook is executed again in a new runtime.

Two checkpoints are maintained:

- `latest_checkpoint.pt` – Most recent training state.
- `best_checkpoint.pt` – Model with the lowest observed validation loss.

Generated text is saved as `generated_text.txt`.

## Future Improvements

- Experiment with dropout and weight decay to reduce overfitting.
- Implement learning-rate scheduling.
- Introduce early stopping based on validation loss.
- Experiment with larger context lengths.
- Explore mixed-precision training for improved GPU efficiency.
- Implement temperature-based sampling and top-k sampling.
- Compare character-level and subword-level tokenization.
- Experiment with deeper Transformer architectures.

## Learning Outcome

This project was built to understand the internal mechanics of GPT-style language models rather than simply using an existing pretrained model.

It demonstrates the implementation of a complete autoregressive Transformer training pipeline, from raw text preprocessing to attention mechanisms, optimization, checkpoint recovery, and text generation.

**The primary objective was to understand how Transformer-based language models learn sequential patterns and generate text through next-token prediction.**