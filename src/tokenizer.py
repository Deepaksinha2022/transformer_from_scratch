from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE

# Create an empty BPE tokenizer; vocabulary
# and merge rules will be learned from our training text
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

print(tokenizer)

dataset = load_dataset("bentrevett/multi30k")

# Combine English and German training sentences so one tokenizer can represent both languages
training_texts = list(dataset["train"]["en"]) + list(dataset["train"]["de"])

print("Total sentences for tokenizer training:", len(training_texts))

# Train BPE merge rules and vocabulary from the English and German training sentences
from tokenizers.trainers import BpeTrainer

trainer = BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    special_tokens=["[UNK]"]
)

tokenizer.train_from_iterator(training_texts, trainer=trainer)

print("Vocabulary size:", tokenizer.get_vocab_size())

# Save the trained BPE tokenizer so the same vocabulary and merge rules can be reused later
tokenizer.save("data/tokenizer.json")

print("Tokenizer saved.")

# Encode one English-German training pair to inspect the learned BPE tokens
english = dataset["train"][0]["en"]
german = dataset["train"][0]["de"]

english_encoded = tokenizer.encode(english)
german_encoded = tokenizer.encode(german)

print("English:", english)
print("English tokens:", english_encoded.tokens)
print("English IDs:", english_encoded.ids)

print("\nGerman:", german)
print("German tokens:", german_encoded.tokens)
print("German IDs:", german_encoded.ids)

# Check whether the tokenizer produces unknown tokens in the training data
unknown_token_id = tokenizer.token_to_id("[UNK]")

unknown_count = 0

for text in training_texts:
    encoded = tokenizer.encode(text)
    unknown_count += encoded.ids.count(unknown_token_id)

print("Unknown token count:", unknown_count)

# Compare the number of words with the number of BPE tokens in the training data
for text in training_texts[:5]:
    word_count = len(text.split())
    token_count = len(tokenizer.encode(text).ids)

    print("Words:", word_count, "| BPE tokens:", token_count)

# Add special tokens needed for padding and sequence boundaries
special_tokens = ["[PAD]", "[BOS]", "[EOS]"]

tokenizer.add_special_tokens(special_tokens)

print("Vocabulary size:", tokenizer.get_vocab_size())
print("PAD ID:", tokenizer.token_to_id("[PAD]"))
print("BOS ID:", tokenizer.token_to_id("[BOS]"))
print("EOS ID:", tokenizer.token_to_id("[EOS]"))

# Verify all special-token IDs before using them in the data pipeline
for token in ["[UNK]", "[PAD]", "[BOS]", "[EOS]"]:
    print(token, "->", tokenizer.token_to_id(token))

# Save the tokenizer with the complete vocabulary and special tokens
tokenizer.save("data/tokenizer.json")

print("Tokenizer saved with special tokens.")


# Encode a sentence and explicitly add beginning-of-sentence and end-of-sentence tokens
text = dataset["train"][0]["de"]

encoded = tokenizer.encode(text)

tokens = ["[BOS]"] + encoded.tokens + ["[EOS]"]
ids = [
    tokenizer.token_to_id("[BOS]")
] + encoded.ids + [
    tokenizer.token_to_id("[EOS]")
]

print("Original:", text)
print("Tokens:", tokens)
print("IDs:", ids)

# Create one reusable function that converts text into token IDs with sentence boundaries
def encode_text(text):
    encoded = tokenizer.encode(text)

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    return [bos_id] + encoded.ids + [eos_id]


encoded_ids = encode_text(dataset["train"][0]["de"])

print("Encoded IDs:", encoded_ids)

# Encode the English source and German target of one translation pair
source_ids = encode_text(dataset["train"][0]["en"])
target_ids = encode_text(dataset["train"][0]["de"])

print("Source IDs:", source_ids)
print("Target IDs:", target_ids)

# Encode every English and German sentence in the training split into token-ID sequences
source_sequences = [encode_text(text) for text in dataset["train"]["en"]]
target_sequences = [encode_text(text) for text in dataset["train"]["de"]]

print("Number of source sequences:", len(source_sequences))
print("Number of target sequences:", len(target_sequences))

# Measure the actual BPE-token length range in the full training split
source_lengths = [len(sequence) for sequence in source_sequences]
target_lengths = [len(sequence) for sequence in target_sequences]

print("Source min:", min(source_lengths))
print("Source avg:", sum(source_lengths) / len(source_lengths))
print("Source max:", max(source_lengths))

print("Target min:", min(target_lengths))
print("Target avg:", sum(target_lengths) / len(target_lengths))
print("Target max:", max(target_lengths))

# Pad sequences to the longest sequence using the tokenizer's PAD token ID
def pad_sequences(sequences):
    pad_id = tokenizer.token_to_id("[PAD]")
    max_length = max(len(sequence) for sequence in sequences)

    padded_sequences = []

    for sequence in sequences:
        padding_length = max_length - len(sequence)
        padded_sequence = sequence + [pad_id] * padding_length
        padded_sequences.append(padded_sequence)

    return padded_sequences

# Test dynamic padding on three training sequences
test_sequences = source_sequences[:3]
padded = pad_sequences(test_sequences)

print("Original lengths:", [len(seq) for seq in test_sequences])
print("Padded lengths:", [len(seq) for seq in padded])
print("Padded sequences:", padded)

# Create an attention mask that marks real tokens as 1 and padding tokens as 0
def create_padding_mask(padded_sequences):
    pad_id = tokenizer.token_to_id("[PAD]")

    return [
        [0 if token_id == pad_id else 1 for token_id in sequence]
        for sequence in padded_sequences
    ]

attention_mask = create_padding_mask(padded)

print("Attention mask:", attention_mask)

import torch

# Convert padded token IDs and their attention masks into PyTorch tensors
input_tensor = torch.tensor(padded, dtype=torch.long)
mask_tensor = torch.tensor(attention_mask, dtype=torch.long)

print("Input shape:", input_tensor.shape)
print("Mask shape:", mask_tensor.shape)
print("Input dtype:", input_tensor.dtype)
print("Mask dtype:", mask_tensor.dtype)

# Dynamically pad a batch of variable-length sequences and create its padding mask
def collate_batch(batch):
    source_batch = [item[0] for item in batch]
    target_batch = [item[1] for item in batch]

    source_padded = pad_sequences(source_batch)
    target_padded = pad_sequences(target_batch)

    source_mask = create_padding_mask(source_padded)
    target_mask = create_padding_mask(target_padded)

    return (
        torch.tensor(source_padded, dtype=torch.long),
        torch.tensor(target_padded, dtype=torch.long),
        torch.tensor(source_mask, dtype=torch.long),
        torch.tensor(target_mask, dtype=torch.long),
    )

# Pair every English source sequence with its corresponding German target sequence
train_pairs = list(zip(source_sequences, target_sequences))

print("Number of training pairs:", len(train_pairs))
print("First pair lengths:", len(train_pairs[0][0]), len(train_pairs[0][1]))

# Test dynamic batching, padding, and masks on four translation pairs
test_batch = train_pairs[:4]

source_tensor, target_tensor, source_mask, target_mask = collate_batch(test_batch)

print("Source shape:", source_tensor.shape)
print("Target shape:", target_tensor.shape)
print("Source mask shape:", source_mask.shape)
print("Target mask shape:", target_mask.shape)

from torch.utils.data import DataLoader

# Create a DataLoader that groups training pairs into batches and applies dynamic padding
train_loader = DataLoader(
    train_pairs,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_batch
)

print("Number of batches:", len(train_loader))

# Inspect the first batch produced by the DataLoader
source_batch, target_batch, source_mask, target_mask = next(iter(train_loader))

print("Source:", source_batch.shape)
print("Target:", target_batch.shape)
print("Source mask:", source_mask.shape)
print("Target mask:", target_mask.shape)

# Encode all validation English and German sentences into token-ID pairs
validation_source = [encode_text(text) for text in dataset["validation"]["en"]]
validation_target = [encode_text(text) for text in dataset["validation"]["de"]]

validation_pairs = list(zip(validation_source, validation_target))

# Create a DataLoader for validation batches using the same dynamic-padding pipeline
validation_loader = DataLoader(
    validation_pairs,
    batch_size=32,
    shuffle=False,
    collate_fn=collate_batch
)

print("Validation pairs:", len(validation_pairs))
print("Validation batches:", len(validation_loader))

# Encode all test English and German sentences into token-ID pairs
test_source = [encode_text(text) for text in dataset["test"]["en"]]
test_target = [encode_text(text) for text in dataset["test"]["de"]]

test_pairs = list(zip(test_source, test_target))

# Create a DataLoader for final test evaluation
test_loader = DataLoader(
    test_pairs,
    batch_size=32,
    shuffle=False,
    collate_fn=collate_batch
)

print("Test pairs:", len(test_pairs))
print("Test batches:", len(test_loader))

# Verify that train, validation, and test DataLoaders produce the expected batch structure
for name, loader in [
    ("train", train_loader),
    ("validation", validation_loader),
    ("test", test_loader),
]:
    source, target, source_mask, target_mask = next(iter(loader))

    print(
        name,
        "| source:", source.shape,
        "| target:", target.shape,
        "| source_mask:", source_mask.shape,
        "| target_mask:", target_mask.shape,
    )