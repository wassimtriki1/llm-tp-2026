from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# ---- Part 1: tokens of the first sentence
phrase = "Artificial intelligence is metamorphosing the world!"
tokens = tokenizer.tokenize(phrase)
print("Tokens:", tokens)

# ---- Part 2: token IDs, and the decoding of each ID on its own
token_ids = tokenizer.encode(phrase)
print("Token IDs:", token_ids)
print("Details per token:")
for tid in token_ids:
    txt = tokenizer.decode([tid])
    print(tid, repr(txt))

# ---- Part 4: a sentence with a very long, rare word
phrase2 = "GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."
tokens2 = tokenizer.tokenize(phrase2)
print("Tokens 2:", tokens2)

# Only the long word (with its leading space, as it appears in the sentence)
long_word_tokens = tokenizer.tokenize(" antidisestablishmentarianism")
print("Long word tokens:", long_word_tokens)
print("Number of sub-tokens:", len(long_word_tokens))
