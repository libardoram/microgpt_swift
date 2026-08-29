# MicroGPT Swift

A compact, educational GPT implementation in pure Swift.

This project trains a tiny character-level transformer on a names dataset and then generates new names. It is designed to be easy to read end-to-end in one file (`microgpt.swift`), while still including the core pieces of modern language modeling:

- a minimal **autograd** engine (`Value`)
- **self-attention** + **MLP** transformer block
- **RMSNorm**
- **Adam** optimizer
- autoregressive token-by-token generation

---

## What this project is (and is not)

### What it is
- A learning project for understanding how GPT-style models work under the hood.
- A Swift-first implementation without PyTorch/TensorFlow.
- Deterministic by default with a fixed random seed (`42`).

### What it is not
- Not production training code.
- Not optimized for large-scale datasets or long context windows.
- Not a full framework/package (single-file educational script).

---

## Dataset

By default, the script uses:

- `https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt`
- **32,033 names** total

On first run, it downloads this file into:

- `input.txt`

Subsequent runs reuse the local file.

---

## Requirements

- Swift 5.9+ (macOS or Linux)

Check your version:

```bash
swift --version
```

---

## Step-by-step: run the project

### 1) Clone and enter the repo

```bash
git clone <repo-url>
cd microgpt_swift
```

> If you already have the repo, just `cd` into it.

### 2) Run with the Swift interpreter (simplest)

```bash
swift microgpt.swift
```

This does three things:
1. Downloads `input.txt` if missing
2. Trains for 1000 steps
3. Prints 20 generated name samples

### 3) Run compiled (recommended for speed)

```bash
swiftc -O microgpt.swift -o microgpt
./microgpt
```

`-O` enables compiler optimizations and is much faster than interpreted mode.

---

## What output to expect

You should see logs like:

```text
num docs: 32033
vocab size: 27
num params: 4192
step 1000 / 1000 | loss ...
--- inference (new, hallucinated names) ---
sample  1: ...
sample  2: ...
```

Notes:
- Loss should generally trend downward during training.
- Because the run is seeded, repeated runs on the same machine/config should be reproducible.

---

## Performance (approximate)

| Method | Time | Speedup |
|--------|------|---------|
| `swift` (interpreted) | ~2:18 | 1x |
| `swiftc -O` (compiled) | ~24s | ~5.7x |

These are rough measurements and may vary by hardware and Swift version.

---

## Model configuration (default hyperparameters)

Defined in `microgpt.swift`:

- vocab size: 27 characters (+ BOS token)
- embedding dimension (`nEmbd`): 16
- block size (`blockSize`): 16
- layers (`nLayer`): 1
- heads (`nHead`): 4
- head dimension: 4
- training steps (`numSteps`): 1000
- learning rate: 0.01
- random seed: 42

---

## How generation works

After training, inference:
1. Starts with BOS token
2. Predicts next-token distribution
3. Samples next token using temperature-scaled softmax
4. Repeats until BOS/end or max context (`blockSize`)

You can tune generation style via:

- `temperature` (lower = safer/more conservative, higher = more random)

---

## Quick customization guide

Open `microgpt.swift` and tweak:

- `numSteps` for training length
- `learningRate` for optimizer step size
- `temperature` for sample diversity
- `blockSize` for context length
- `nEmbd` / `nLayer` / `nHead` for model capacity

Then rerun:

```bash
swiftc -O microgpt.swift -o microgpt
./microgpt
```

---

## Troubleshooting

### `Failed to download dataset`
- Check internet connection.
- If GitHub is blocked, manually place the dataset in `input.txt` (one name per line).

### `swift: command not found`
- Install Swift from [swift.org](https://www.swift.org/download/).

### Training is slow
- Use compiled mode (`swiftc -O`) instead of interpreted mode (`swift`).

### Different results than expected
- Ensure you're running the latest `microgpt.swift`.
- Confirm `input.txt` has the expected dataset.

---

## File structure

```text
microgpt_swift/
├── microgpt.swift   # Main implementation (training + inference)
├── README.md        # This guide
└── input.txt        # Downloaded dataset (created on first run)
```

---

## Background / references

This project follows the MicroGPT-style educational approach popularized by Andrej Karpathy.

- Translation write-up: [From Python ML to Swift: Translating MicroGPT](https://dev.to/libar/from-python-ml-to-swift-translating-microgpt-3ojp)
- Standalone Swift gist: <https://gist.github.com/libardoram/e7168a6513640921dd96148d33fd9302>
