<div align="center">

# 🤖 Transformer from Scratch

**A minimal, readable PyTorch implementation of the Transformer from *Attention Is All You Need* (Vaswani et al., 2017).**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MPS-000000?logo=apple&logoColor=white)

</div>

---

## 📖 Overview

This repo builds a full encoder–decoder Transformer using only `torch.nn` building blocks (`Linear`, `Embedding`, `LayerNorm`, `Dropout`). There's no `nn.Transformer` and no `nn.MultiheadAttention`. Every attention score is computed by hand with `torch.einsum`.

| Component | What it does |
|---|---|
| `SelfAttention` | Multi-head scaled dot-product attention |
| `TransformerBlock` | Attention → Add & Norm → Feed-Forward → Add & Norm |
| `Encoder` | Token + positional embeddings, then a stack of `N` Transformer blocks |
| `DecoderBlock` | Masked self-attention, then cross-attention over the encoder output |
| `Decoder` | Embeddings → a stack of `N` decoder blocks → projection to the vocabulary |
| `Transformer` | Wires the encoder and decoder together and builds the masks |

---

## 🏗️ Architecture

```mermaid
flowchart BT
    SRC["Source tokens<br/>(N, src_len)"] --> SEMB["Word Embedding<br/>+ Positional Embedding"]
    TRG["Target tokens<br/>(N, trg_len)"] --> TEMB["Word Embedding<br/>+ Positional Embedding"]

    subgraph ENC["Encoder · × num_layers"]
        direction BT
        E1["Multi-Head Self-Attention"] --> E2["Add & LayerNorm"]
        E2 --> E3["Feed-Forward<br/>Linear → ReLU → Linear"]
        E3 --> E4["Add & LayerNorm"]
    end

    subgraph DEC["Decoder · × num_layers"]
        direction BT
        D1["Masked Multi-Head<br/>Self-Attention"] --> D2["Add & LayerNorm"]
        D2 --> D3["Multi-Head<br/>Cross-Attention"]
        D3 --> D4["Add & LayerNorm"]
        D4 --> D5["Feed-Forward<br/>Linear → ReLU → Linear"]
        D5 --> D6["Add & LayerNorm"]
    end

    SEMB --> E1
    TEMB --> D1
    E4 -- "keys & values" --> D3
    D6 --> OUT["Linear → logits<br/>(N, trg_len, trg_vocab_size)"]

    classDef enc fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef dec fill:#fce7f3,stroke:#db2777,color:#831843
    classDef io fill:#f3f4f6,stroke:#6b7280,color:#111827
    class E1,E2,E3,E4 enc
    class D1,D2,D3,D4,D5,D6 dec
    class SRC,TRG,SEMB,TEMB,OUT io
```

In the code, the decoder block reuses `TransformerBlock` for its second half: cross-attention, Add & Norm, feed-forward, Add & Norm. The **query** comes from the decoder, and the **keys and values** come from the encoder output.

---

## 🔍 Multi-Head Attention

```mermaid
flowchart TB
    IN["values, keys, query<br/>(N, len, embed_size)"] --> SPLIT["Split into heads<br/>(N, len, heads, head_dim)"]
    SPLIT --> PROJ["Linear projections<br/>W_V · W_K · W_Q"]
    PROJ --> QK["Q · Kᵀ<br/>einsum nqhd,nkhd → nhqk"]
    QK --> SCALE["÷ √head_dim"]
    SCALE --> MASK["Mask<br/>fill with −1e20"]
    MASK --> SM["Softmax<br/>over keys"]
    SM --> AV["Attention · V<br/>einsum nhql,nlhd → nqhd"]
    AV --> CAT["Concat heads<br/>(N, q_len, embed_size)"]
    CAT --> FC["fc_out"]

    classDef step fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    class SPLIT,PROJ,QK,SCALE,MASK,SM,AV,CAT,FC step
```

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

Each of the `heads` heads attends over a `head_dim = embed_size / heads` slice of the embedding. The heads' outputs are concatenated and mixed by `fc_out`.

### Tensor shapes

| Tensor | Shape |
|---|---|
| queries / keys / values after the split | `(N, len, heads, head_dim)` |
| `energy` = Q·Kᵀ | `(N, heads, query_len, key_len)` |
| `attention` after softmax | `(N, heads, query_len, key_len)` |
| output before `fc_out` | `(N, query_len, heads · head_dim)` |

---

## 🎭 Masks

**Source padding mask**: `(N, 1, 1, src_len)`. This mask stops attention from looking at `<pad>` tokens.

```
src:   [ 1  5  6  4  3  9  5  2  0 ]
mask:  [ 1  1  1  1  1  1  1  1  0 ]   ← pad (0) is masked out
```

**Target causal mask**: `(N, 1, trg_len, trg_len)`. Position `i` can only see positions `≤ i`, so the decoder can't peek at future tokens.

```
        k0 k1 k2 k3
   q0 [  1  0  0  0 ]
   q1 [  1  1  0  0 ]
   q2 [  1  1  1  0 ]
   q3 [  1  1  1  1 ]
```

---

## ⚙️ Hyperparameters

| Parameter | Default | Meaning |
|---|---|---|
| `embed_size` | `256` | Model dimension *d_model* |
| `num_layers` | `6` | Encoder and decoder blocks |
| `heads` | `8` | Attention heads, so `head_dim = 32` |
| `forward_expansion` | `4` | FFN hidden size = `4 × embed_size` |
| `dropout` | `0` | Dropout probability |
| `max_length` | `100` | Max sequence length for the positional embeddings |
| `device` | `"mps"` | `"cuda"` / `"cpu"` / `"mps"` |

---

## 🚀 Quick Start

```bash
pip install torch
python main.py
```

```python
import torch
from main import Transformer

device = torch.device("mps")  # or "cuda" / "cpu"

src = torch.tensor([[1, 5, 6, 4, 3, 9, 5, 2, 0],
                    [1, 8, 7, 3, 4, 5, 6, 7, 2]]).to(device)
trg = torch.tensor([[1, 7, 4, 3, 5, 9, 2, 0],
                    [1, 5, 6, 2, 4, 7, 6, 2]]).to(device)

model = Transformer(src_vocab_size=10, trg_vocab_size=10,
                    src_pad_idx=0, trg_pad_idx=0, device=device).to(device)

out = model(src, trg[:, :-1])   # teacher forcing: feed target shifted right
print(out.shape)                # torch.Size([2, 7, 10])
```

---

## 📝 Implementation notes

- **Post-LayerNorm.** `LayerNorm(x + Sublayer(x))` is applied after each residual, as in the original paper.
- **Learned positional embeddings.** Positions use `nn.Embedding(max_length, embed_size)` rather than sinusoidal encodings.
- **Shared per-head projections.** The Q/K/V `Linear` layers map `head_dim → head_dim` and are shared across heads. The paper instead uses a full `embed_size → embed_size` projection, which gives each head its own weights.
- **`einsum` everywhere.** The attention math is written as `einsum` strings, which makes the tensor dimensions explicit.

---

## 📚 References

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), NeurIPS 2017
- Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/)
- Harvard NLP, [*The Annotated Transformer*](https://nlp.seas.harvard.edu/annotated-transformer/)
