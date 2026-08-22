import torch
import torch.nn as nn

VOCAB_SIZE = 8003
EMBEDDING_DIM = 512

# Create a learnable lookup table: each token ID maps to a 512-dimensional vector
token_embedding = nn.Embedding(
    num_embeddings=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM
)

print(token_embedding)

# Convert actual token IDs from Day 1 into 512-dimensional embedding vectors
sample_ids = torch.tensor([[8001, 260, 3032, 139, 8002]])

embedded = token_embedding(sample_ids)

print("Input shape:", sample_ids.shape)
print("Embedding shape:", embedded.shape)

import math

MAX_LENGTH = 100

# Create a positional encoding matrix with one 512-dimensional vector per position
positional_encoding = torch.zeros(MAX_LENGTH, EMBEDDING_DIM)

print("Positional encoding shape:", positional_encoding.shape)

# Fill each position with alternating sine and cosine signals across the 512 dimensions
for pos in range(MAX_LENGTH):
    for i in range(0, EMBEDDING_DIM, 2):
        positional_encoding[pos, i] = math.sin(
            pos / (10000 ** (i / EMBEDDING_DIM))
        )

        positional_encoding[pos, i + 1] = math.cos(
            pos / (10000 ** (i / EMBEDDING_DIM))
        )

# Compare positional signals at different token positions
print("Position 0:", positional_encoding[0, :8])
print("Position 1:", positional_encoding[1, :8])
print("Position 2:", positional_encoding[2, :8])
print("Position 3:", positional_encoding[3, :8])

import matplotlib.pyplot as plt

# Plot the first 4 positional dimensions across the first 50 token positions
plt.figure(figsize=(10, 5))

# for i in range(4):
#     plt.plot(
#         positional_encoding[:50, i].numpy(),
#         label=f"Dimension {i}"
#     )

# plt.xlabel("Token position")
# plt.ylabel("Positional value")
# plt.title("Sinusoidal Positional Encoding")
# plt.legend()
# plt.show()

# Add the positional signal to each token embedding
sequence_length = embedded.size(1)

position_signal = positional_encoding[:sequence_length, :]

combined = embedded + position_signal.unsqueeze(0)

print("Token embedding shape:", embedded.shape)
print("Position signal shape:", position_signal.unsqueeze(0).shape)
print("Combined shape:", combined.shape)

# Test the embedding layer with one real batch from the Day 1 DataLoader
from tokenizer import train_loader

source_batch, target_batch, source_mask, target_mask = next(iter(train_loader))

real_embedded = token_embedding(source_batch)

print("Real source batch shape:", source_batch.shape)
print("Real embedded shape:", real_embedded.shape)

# Add positional information to every token in the real batch
real_sequence_length = real_embedded.size(1)

real_position_signal = positional_encoding[:real_sequence_length, :]

real_combined = real_embedded + real_position_signal.unsqueeze(0)

print("Real embedding shape:", real_embedded.shape)
print("Real position signal shape:", real_position_signal.unsqueeze(0).shape)
print("Real combined shape:", real_combined.shape)

# Verify that positional encoding changes the token representation
print("Before positional encoding:", real_embedded[0, 0, :8])
print("Positional signal:", real_position_signal[0, :8])
print("After positional encoding:", real_combined[0, 0, :8])

class EmbeddingWithPosition(nn.Module):
    # Combine token embeddings with fixed sinusoidal positional encoding

    def __init__(self, vocab_size, embedding_dim, max_length):
        super().__init__()

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

        self.register_buffer(
            "positional_encoding",
            positional_encoding[:max_length]
        )

    # Convert token IDs into embeddings and add positional information

    def forward(self, token_ids):
        embedded = self.token_embedding(token_ids)

        sequence_length = embedded.size(1)

        position_signal = self.positional_encoding[:sequence_length]

        return embedded + position_signal.unsqueeze(0)

# Test the reusable embedding + positional encoding module with a real batch
embedding_with_position = EmbeddingWithPosition(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    max_length=MAX_LENGTH
)

final_output = embedding_with_position(source_batch)

print("Input shape:", source_batch.shape)
print("Final output shape:", final_output.shape)

# Verify which tensors are trainable parameters and which are fixed buffers
print("Trainable parameters:")
for name, parameter in embedding_with_position.named_parameters():
    print(name, parameter.shape)

print("\nBuffers:")
for name, buffer in embedding_with_position.named_buffers():
    print(name, buffer.shape)