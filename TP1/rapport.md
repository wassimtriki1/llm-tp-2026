# TP1 – Language models: tokenizer, positions, probabilities, generation

**Student:** Wassim Triki

## Setup

I worked on my own PC, inside Ubuntu on WSL2. GPT-2 is small, so the CPU is enough.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers plotly scikit-learn
```

| Tool | Version |
|---|---|
| Python | 3.12.3 |
| torch | 2.15.0+cpu |
| transformers | 5.26.0 |
| plotly | 7.2.0 |
| scikit-learn | 1.9.1 |

---

## Exercise 1 – The GPT-2 tokenizer

### 1.1 Tokens of the first sentence

Sentence: `"Artificial intelligence is metamorphosing the world!"`

Code: `tokens = tokenizer.tokenize(phrase)` (file `ex1_tokenizer.py`).

Output:

```
Tokens: ['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

![Run of ex1_tokenizer.py](img/ex1_tokenizer_run.png)

**Why do some tokens start with `Ġ`?**
`Ġ` is simply how GPT-2 writes a space. The tokenizer works on bytes, and it maps the space byte to this printable character so we can see it. A token like `Ġintelligence` really means " intelligence": the word *and* the space before it. This way, the model knows where a word begins. It also explains why "Art" at the start of the sentence has no `Ġ`: nothing came before it, so there is no space. The same word with a space in front would be a different token.

### 1.2 Token IDs

Code: `token_ids = tokenizer.encode(phrase)`, then `tokenizer.decode([tid])` for each ID.

```
Token IDs: [8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Token (decoded) | ID | Remark |
|---|---|---|
| `'Art'` | 8001 | Start of "Artificial", no space before it |
| `'ificial'` | 9542 | The rest of the word, glued to the previous piece |
| `' intelligence'` | 4430 | Whole common word, with its leading space |
| `' is'` | 318 | Very common word, small ID |
| `' met'` | 1138 | First piece of the rare word "metamorphosing" |
| `'amorph'` | 37670 | Middle piece, no space |
| `'osing'` | 2752 | Last piece of the rare word |
| `' the'` | 262 | Most frequent word, smallest ID |
| `' world'` | 995 | Whole word, with a space |
| `'!'` | 0 | Punctuation, its own token, no space |

**Tokens vs token IDs.** A token is a piece of text. A token ID is the number of that piece in GPT-2's vocabulary (about 50,000 entries). The model never sees text: it only sees the IDs. Decoding is just the reverse lookup, which is how I checked my results.

### 1.3 What I notice about the splitting

1. **Common words stay in one piece.** ` intelligence`, ` is`, ` the` and ` world` are single tokens. They appear so often in training text that BPE has a token for each.
2. **Rare words are cut into sub-words.** "metamorphosing" became `met` + `amorph` + `osing`. Even "Artificial" was cut into `Art` + `ificial` at the start of the sentence.
3. **Punctuation is separate.** The `!` is its own token and does not carry a space.
4. **Spaces are glued to the next word**, not separate tokens (`Ġis`, `Ġthe`).

This matches the idea of BPE: it starts from small units and merges the pairs that appear most often. Frequent fragments become one token and are reused everywhere. A word that is not frequent is built from smaller fragments that are frequent. So the model has no "unknown word": it can always spell a word out in pieces.

### 1.4 A very long, rare word

Sentence: `"GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."`

```
Tokens 2: ['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE', 'Ġtoken', 'ization', 'Ġto', 'Ġprocess',
           'Ġunusual', 'Ġwords', 'Ġlike', 'Ġant', 'idis', 'establishment', 'arian', 'ism', '.']
Long word tokens: ['Ġant', 'idis', 'establishment', 'arian', 'ism']
Number of sub-tokens: 5
```

The word *antidisestablishmentarianism* is split into **5 sub-tokens**: `Ġant | idis | establishment | arian | ism`.

It is cut like this because the whole word is far too rare to have its own token. BPE falls back to the biggest frequent pieces it knows. `establishment`, `arian` and `ism` are common in English, so they are single tokens. The pieces `ant` and `idis` are not real meaningful parts (the real prefix is "anti-dis-"). This shows that BPE splits by **frequency, not by grammar or meaning**. The same thing happens to the abbreviations: `GPT` became `G` + `PT`, and `BPE` became `ĠB` + `PE`.

---

## Exercise 2 – Positional encodings in GPT-2

### 2.1 Shape of the position matrix

Code (`ex2_positions.py`): `position_embeddings = model.wpe.weight`.

```
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
```

![Run of ex2_positions.py](img/ex2_run.png)

(The first run failed because `pandas` was missing. Plotly needs it, so I installed it with `pip install pandas` and ran the script again. The screenshot shows the second, working run.)

**What the two numbers mean.** The matrix has one row per position and one column per feature. So there are **1024 positions**, and each position is described by a **768-number vector**. 768 is also the size of a token embedding (`n_embd`), which is on purpose: the model simply *adds* the position vector to the token vector, so they must have the same size.

**What `n_positions = 1024` means for a causal language model.** It is the maximum context length: GPT-2 can look at at most 1024 tokens at a time. A causal model predicts the next token using only the tokens before it, and it needs a position vector for each of them. There is no vector for position 1025, so a longer text must be cut or processed in pieces.

### 2.2 PCA of the first 50 positions

File: `positions_50.html`. PCA keeps 51.3 % + 34.1 % = **85 %** of the variance on its two axes.

![PCA of positions 0-50](img/positions_50.png)

What I see:
- Position **0 is far away from all the others**, alone in the top-left corner.
- Positions 1 to 49 form **one smooth, continuous curve**, a bit like a hook: it goes down, flattens near the bottom, and then climbs slowly to the right.
- **Neighbouring positions are neighbours on the plot** (for example 20, 21, 22 follow each other in order). There are no separate clusters, just an ordered path.
- The points are well spread at the beginning (positions 1 to 10) and get **closer and closer** towards the end: above position 40 they almost overlap.

**Why use PCA?** Each position lives in 768 dimensions, and nobody can look at that. PCA finds the two directions along which the points vary the most and projects everything onto them. Here those two axes keep 85 % of the variation, so the picture is a fairly faithful summary. It is still a summary: the 15 % that is lost can hide some structure.

### 2.3 PCA of the first 200 positions

File: `positions_200.html`. The two axes keep 53.5 % + 29.1 % = **83 %** of the variance.

![PCA of positions 0-200](img/positions_200.png)

**0–50 vs 0–200.** With 200 positions the "hook" becomes much clearer: it is only the beginning of a **big smooth loop**. The curve starts at the top right, goes around the right side, crosses the bottom, and climbs back up on the left until position 199. It is open (the end does not come back to the start). The two points that sit apart from the loop in the top right are labelled 0 and 1 in the plot, so the very first positions behave a little differently from the rest. The small scale hid this, because on 0–50 the plot is dominated by the outlier at position 0.

**My hypothesis.** GPT-2 *learned* these vectors from data (nobody designed them), and yet they end up on a clean, smooth path. This suggests that the model organises positions by distance: close positions have similar vectors, far positions have different ones, so it can tell "just before" from "far before". A slow, smooth curve is also what we would expect from a code that mixes slow and fast changes with position. The first positions are special, which makes sense because they are the start of every text. I only looked at two PCA axes, so I cannot say what the other directions contain, and I did not test whether positions near 1024 are as well organised.

---

## Exercise 3 – Probabilities and perplexity

### 3.1 Probability of each token

Code (`ex3_probs.py`): `probs = torch.softmax(logits, dim=-1)`, then for each position `t` I read `probs[0, t-1, token_id]`.

Sentence: `"Artificial intelligence is fascinating."`

| t | Token | P(token given the previous ones) |
|---|---|---|
| 1 | `ificial` | 1.920e-05 |
| 2 | ` intelligence` | 1.505e-01 |
| 3 | ` is` | 1.955e-01 |
| 4 | ` fascinating` | 6.504e-04 |
| 5 | `.` | 1.773e-01 |

![Run of ex3_probs.py](img/ex3_run.png)

(The line "Could not reach the Hub ... Using cached commit hash" only means the network did not answer for a moment, so the already downloaded model was used.)

**Why do we read token `t` at position `t-1`?** The logits at position `t-1` are the model's guess for *what comes next*, after having read tokens 0 to `t-1`. So they describe the distribution of token `t`. The logits at the last position predict a token that is not in the sentence. The first token has no probability here, because nothing comes before it, so only 5 tokens are scored out of 6.

Remarks: `ificial` after `Art` is very unlikely (1.9e-05) because this split is unusual. ` fascinating` after "is" is possible but rare (6.5e-04). Function words and the final dot are much more likely.

### 3.2 Log-probability and perplexity

Code: `total_logp += lp`, `n += 1`, `avg_neg_logp = -total_logp / n`, `perplexity = exp(avg_neg_logp)`. I work with log-probabilities because multiplying many small probabilities would underflow to 0.

| Sentence | Scored tokens | Total log-prob | Perplexity |
|---|---|---|---|
| Artificial intelligence is fascinating. | 5 | −23.455 | **108.96** |

**What perplexity measures.** It is the exponential of the average "surprise" per token. A perplexity of 109 means that, on average, the model was as unsure as if it had to choose between about 109 equally likely tokens at each step. Lower means the model finds the text more natural and predictable. A perplexity of 1 would mean it predicted every token with certainty. It is a measure of how well the *model* fits the text, not of how true or good the text is. With only 5 scored tokens, the number is quite noisy.

### 3.3 Word order matters

| Sentence | Total log-prob | Perplexity |
|---|---|---|
| Artificial intelligence is fascinating. | −23.455 | 108.96 |
| Artificial fascinating intelligence is. | −42.165 | **4595.90** |

The shuffled sentence has the same words but a perplexity about **42 times higher**. GPT-2 learned the regular patterns of English from huge amounts of text: adjectives come before nouns, a sentence rarely ends with "is", and so on. "fascinating intelligence is." breaks these habits, so each next word is a surprise. The model does not "know grammar" as rules; it has learned what usually follows what, and an ungrammatical order is just very rare in its training data.

### 3.4 A sentence in French

| Sentence | Scored tokens | Total log-prob | Perplexity |
|---|---|---|---|
| L'intelligence artificielle est fascinante. | 10 | −59.481 | **383.04** |

The French sentence is worse than the correct English one (383 vs 109), but much better than the shuffled English one (4596). So GPT-2 does know some French, but it is mainly trained on English text. French words are less frequent in its data, and the sentence is cut into more pieces (10 scored tokens against 5), which gives the model more chances to be surprised. Because the number of tokens and the vocabulary are different, this comparison is only rough.

### 3.5 Top-10 next tokens after "Artificial intelligence is"

| Token | Probability |
|---|---|
| ` a` | 1.205e-01 |
| ` the` | 5.254e-02 |
| ` not` | 4.324e-02 |
| ` an` | 3.092e-02 |
| ` now` | 2.062e-02 |
| ` one` | 1.890e-02 |
| ` also` | 1.880e-02 |
| ` already` | 1.716e-02 |
| ` becoming` | 1.606e-02 |
| ` just` | 1.422e-02 |

These are all plausible continuations ("is a ...", "is not ...", "is becoming ..."). Every token starts with a space, and there is **no punctuation** in the top 10, which makes sense after "is". The best guess has only 12 % probability and the top 10 together have about 35 %, so the model is quite unsure: many continuations are possible.

---

## Exercise 4 – Text generation methods

Prompt for everything: `"The future of artificial intelligence is"`. In all calls `max_length=50`, which counts the prompt tokens too, so the texts are cut after 50 tokens, sometimes in the middle of a sentence. The complete output is in `ex4_output.txt`.

### 4.1 Seed

**Seed = 42** (and seeds 1 to 5 for the sampling runs). We fix the seed because sampling is random: with the same seed, the same text comes out, so my results can be checked and compared fairly (for example with and without a repetition penalty).

### 4.2 Greedy decoding

At each step greedy takes the single most likely token.

![Greedy decoding](img/ex4_greedy.png)

```
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer
science at the University of California, Berkeley. "But we're not
```

I ran it 3 times and the output was **identical** (`All 3 runs identical: True`). Greedy has no randomness: the same input gives the same most-likely token at every step. Note that the quote and the professor are invented by the model. It writes text that *sounds* right, not text that is true.

### 4.3 Sampling (temperature 0.7, top-k 50, top-p 0.95)

Two of the five generations:

- **Seed 2:** "The future of artificial intelligence is not clear, but that could change. The early progress of AI has been largely due to the ability to do some things fairly quickly, ..."
- **Seed 5:** "The future of artificial intelligence is uncertain. Although it has the potential to revolutionize the way we think, it may not be for good. Advertisement ..."

**Compared with greedy:** the five texts are all different, so sampling gives much more **diversity**. It also gives more surprises: seed 4 drifts into a made-up dialogue ("MR. JOHNSON: ..."), and seed 5 includes the word "Advertisement". Some runs repeat themselves (seed 3 says "the future of the Internet of Things" three times, seed 4 repeats a whole sentence), so sampling does not remove repetition.

**What the settings do:**
- **Temperature** reshapes the probabilities. Low (<1) makes the best tokens even more likely (safer text); high (>1) flattens them (more random text).
- **Top-k = 50** keeps only the 50 most likely tokens and throws the rest away.
- **Top-p = 0.95** keeps the smallest set of tokens whose probabilities add up to 95 %. It adapts to how sure the model is.

### 4.4 Repetition penalty

Same seed (1) and same sampling settings:

- **Without penalty:** "The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting ..."
- **With `repetition_penalty=2.0`:** "The future of artificial intelligence is up in the air, and it may not be as interesting or useful to us humans. But we're going down a path where our ability for thinking about things could become less important than ever before." (Photo:"

The repeated phrase "the future of artificial intelligence" disappears with the penalty. The side effect is that the text becomes vaguer, and it jumps to other topics (the "(Photo:" at the end). A penalty of 2.0 is strong: the model is pushed away from words it has already used, even when repeating them would have been natural.

### 4.5 Very low and very high temperature

- **T = 0.1:** "The future of artificial intelligence is uncertain. But the future of artificial intelligence is not. The future of artificial intelligence is not. The future of artificial intelligence is not. ..."
- **T = 2.0:** "The future of artificial intelligence is up in the air again in 2014 as Google unveils its new platform called MachineStory-AI called Watson from the Stanford Institute for Artificial Intelligence (SetBorg). ..."

This is the trade-off between **coherence and diversity**. At 0.1 the model nearly always picks the top token, so the text is correct and calm but gets stuck in a loop and says almost nothing new. At 2.0 the probabilities are flattened, so unlikely tokens are chosen often: the text is varied, but it invents names ("MachineStory-AI", "SetBorg"), mixes facts and loses its meaning. A medium value like 0.7 is a compromise.

### 4.6 Beam search (5 beams)

```
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

Beam search keeps the 5 best partial sentences at each step and returns the one with the highest total probability. Compared with greedy and sampling: the sentence is fluent and "safe", but it is **generic** (a typical formula) and **heavily repetitive**: the same sentence appears three times. It is the most probable text overall, but also the least diverse and not necessarily the most interesting.

### 4.7 More beams and timing

| Setting | Time |
|---|---|
| greedy | 1.14 s |
| `num_beams = 5` | 1.93 s |
| `num_beams = 10` | 2.69 s |
| `num_beams = 20` | 3.17 s |

(`max_length=50`, GPT-2 small on CPU, one measurement each, so approximate. The greedy time probably also includes some start-up cost of the first call.)

More beams means more time. At every step the model has to score and extend as many candidate sentences as there are beams, so the work grows with the number of beams, and the candidates must be ranked and pruned. In my measurements the time grew less than proportionally (20 beams took about 3 times as long as greedy, not 20 times), probably because the beams are computed together in one batch.

---

## What I learned

- A tokenizer cuts text into frequent pieces (BPE). Rare words become several tokens, and a space is part of the token that follows it.
- GPT-2 learns position vectors that form a smooth path, so nearby positions have similar vectors.
- A language model gives a probability to every next token, and perplexity turns that into one number of "surprise". It was low for natural English, high for shuffled English, and in between for French.
- The way we pick the next token matters as much as the model: greedy and beam search are repetitive, sampling is diverse but can drift, and temperature, top-k, top-p and penalties move the balance between the two.

## Files in this folder

- `ex1_tokenizer.py`, `ex2_positions.py`, `ex3_probs.py`, `ex4_generation.py`: the code.
- `positions_50.html`, `positions_200.html`: the interactive PCA plots.
- `ex4_output.txt`: the full output of exercise 4.
- `requirements.txt`: library versions.
