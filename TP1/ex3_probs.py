import math
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()


# ---- 1. Conditional probability of each token
phrase = "Artificial intelligence is fascinating."
inputs = tokenizer(phrase, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits          # (1, seq_len, vocab)

probs = torch.softmax(logits, dim=-1)
input_ids = inputs["input_ids"][0]
print("== Probability of each token given the previous ones ==")
for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    p = probs[0, t - 1, tok_id].item()
    print(t, repr(tokenizer.decode([tok_id])), f"{p:.3e}")


# ---- 2. Total log-probability and perplexity (works for any sentence)
def score(text):
    inp = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        lg = model(**inp).logits
    log_probs = torch.log_softmax(lg, dim=-1)
    ids = inp["input_ids"][0]
    total_logp, n = 0.0, 0
    for t in range(1, len(ids)):
        lp = log_probs[0, t - 1, ids[t].item()].item()
        total_logp += lp
        n += 1
    avg_neg_logp = -total_logp / n
    return total_logp, avg_neg_logp, math.exp(avg_neg_logp), n


print("\n== Log-probability and perplexity ==")
for text in [
    "Artificial intelligence is fascinating.",
    "Artificial fascinating intelligence is.",
    "L'intelligence artificielle est fascinante.",
]:
    total_logp, avg_neg_logp, ppl, n = score(text)
    print(text)
    print(f"  scored tokens: {n} | total_logp: {total_logp:.3f} | avg_neg_logp: {avg_neg_logp:.3f} | perplexity: {ppl:.2f}")


# ---- 3. Top-10 next tokens after a prefix
prefix = "Artificial intelligence is"
inp = tokenizer(prefix, return_tensors="pt")
with torch.no_grad():
    logits2 = model(**inp).logits
last_logits = logits2[0, -1, :]
last_probs = torch.softmax(last_logits, dim=-1)
vals, idx = torch.topk(last_probs, k=10)
print(f"\n== Top-10 next tokens after: {prefix!r} ==")
for p, tid in zip(vals.tolist(), idx.tolist()):
    print(repr(tokenizer.decode([tid])), f"{p:.3e}")
