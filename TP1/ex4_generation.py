import time
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")


def gen(seed=None, **kwargs):
    """One generation. max_length=50 counts the prompt tokens too."""
    if seed is not None:
        torch.manual_seed(seed)
    out = model.generate(**inputs, max_length=50, pad_token_id=tokenizer.eos_token_id, **kwargs)
    return tokenizer.decode(out[0], skip_special_tokens=True)


def title(t):
    print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70)


title(f"SEED used: {SEED}")

title("1. Greedy decoding (3 runs)")
greedy = [gen(do_sample=False) for _ in range(3)]
print(greedy[0])
print("All 3 runs identical:", greedy[0] == greedy[1] == greedy[2])

title("2. Sampling: temperature=0.7, top_k=50, top_p=0.95 (5 seeds)")
for s in [1, 2, 3, 4, 5]:
    print(f"SEED {s}")
    print(gen(s, do_sample=True, temperature=0.7, top_k=50, top_p=0.95))
    print("-" * 40)

title("3. Repetition penalty (same seed 1, same sampling parameters)")
print("WITHOUT penalty:")
print(gen(1, do_sample=True, temperature=0.7, top_k=50, top_p=0.95))
print("\nWITH repetition_penalty=2.0:")
print(gen(1, do_sample=True, temperature=0.7, top_k=50, top_p=0.95, repetition_penalty=2.0))

title("4. Very low and very high temperature (top_k=50, top_p=0.95, seed 1)")
for temp in [0.1, 2.0]:
    print(f"temperature = {temp}")
    print(gen(1, do_sample=True, temperature=temp, top_k=50, top_p=0.95))
    print("-" * 40)

title("5. Beam search, num_beams=5")
print(gen(do_sample=False, num_beams=5, early_stopping=True))

title("6. Beam search timing")
t0 = time.perf_counter()
gen(do_sample=False)
print(f"greedy         : {time.perf_counter() - t0:.2f} s")
for nb in [5, 10, 20]:
    t0 = time.perf_counter()
    gen(do_sample=False, num_beams=nb, early_stopping=True)
    print(f"num_beams = {nb:2d} : {time.perf_counter() - t0:.2f} s")
