# MicroGPT Swift

A Swift port of Andrej Karpathy's MicroGPT-style reference: a minimal implementation of a GPT-like transformer trained from scratch on a names dataset.

## Concept

This is a compact, educational implementation of a GPT-style language model in pure Swift. It demonstrates:

- **Autograd**: A minimal automatic differentiation system for backpropagation
- **Transformer Architecture**: Multi-head self-attention + MLP blocks with RMSNorm
- **Character-level Tokenization**: Simple character-based vocabulary
- **Adam Optimizer**: Training with adaptive moment estimation

The model trains on a dataset of names (32,033 names from `karpathy/makemore`) and learns to generate new, novel names.

## Original MicroGPT

This port is based on Andrej Karpathy's microgpt.py shared publicly in his posts/talks. The previously referenced GitHub URL (`karpathy/microgpt`) is no longer available.

- Swift translation write-up: [From Python ML to Swift: Translating MicroGPT](https://dev.to/libar/from-python-ml-to-swift-translating-microgpt-3ojp)
- Standalone Swift gist: <https://gist.github.com/libardoram/e7168a6513640921dd96148d33fd9302>

## Further Reading

For more details on this experiment, check out the author's blog post: [From Python ML to Swift: Translating MicroGPT](https://dev.to/libar/from-python-ml-to-swift-translating-microgpt-3ojp)

## Requirements

- Swift 5.9+ (macOS or Linux with Swift installed)

## How to Run

### Option 1: Interpret with Swift (Interactive)

Run the script directly with Swift's interpreter:

```bash
swift microgpt.swift
```

This will:
1. Download the names dataset (if not present)
2. Train the model for 1000 steps
3. Generate 20 new names

### Option 2: Compile with swiftc

Compile to a native executable for better performance:

```bash
swiftc -O microgpt.swift -o microgpt
./microgpt
```

The `-O` flag enables optimizations for faster execution.

## Performance Benchmarks

| Method | Time | Speedup |
|--------|------|---------|
| `swift` (interpreted) | ~2:18 | 1x |
| `swiftc -O` (compiled) | ~24s | ~5.7x |

### Results

Both methods produce equivalent results. Example generated names:
```
sample  1: lyriya
sample  2: karrien
sample  3: Tama
...
```

## Hyperparameters

- vocab size: 27 characters
- embedding dimension: 16
- block size: 16
- num layers: 1
- num heads: 4
- head dimension: 4
- training steps: 1000
- learning rate: 0.01
- random seed: 42 (deterministic run)

## File Structure

```
microgpt_swift/
├── microgpt.swift   # Main implementation
└── README.md        # This file
```
