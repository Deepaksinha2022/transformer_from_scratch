from datasets import load_dataset

dataset = load_dataset("bentrevett/multi30k")

print(dataset)
print(dataset["train"][0])

print("First English sentence:")
print(dataset["train"][0]["en"])

print("\nFirst German sentence:")
print(dataset["train"][0]["de"])

print("\nNumber of training examples:")
print(len(dataset["train"]))


#Checking the Split in dataset
for split in dataset:
    print(split, len(dataset[split]))

# Check Sentence lengths
for split in dataset:
    lengths = [len(row["en"].split()) for row in dataset[split]]
    print(split, "max English words:", max(lengths))


# Check the minimum, average, and maximum English sentence length
for split in dataset:
    lengths = [len(row["en"].split()) for row in dataset[split]]

    print(
        split,
        "min:", min(lengths),                                                                                                                             
        "avg:", sum(lengths) / len(lengths),
        "max:", max(lengths)
    )

# Extract all English and German training sentences for tokenizer training
english_texts = dataset["train"]["en"]
german_texts = dataset["train"]["de"]

print("English sentences:", len(english_texts))
print("German sentences:", len(german_texts))