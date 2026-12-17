# Research

Facts found online, with their source. Each claim says whether we read the
source ourselves or only saw it in a search snippet.

## enwik8

- It is the first 100,000,000 bytes of an English Wikipedia XML dump. It is
  UTF-8 XML, mostly English text. It is also the data of the original Hutter
  Prize. Source: https://mattmahoney.net/dc/textdata.html (read).
- Download: https://mattmahoney.net/dc/enwik8.zip, 36,445,475 bytes zipped.
  Source: same page (read).
- Checksums of the unzipped file, to verify our download. Source: same page
  (read).
  - Size: 100,000,000 bytes
  - MD5: `a1fa5ffddb56f4953e226637dabbb36a`
  - SHA-1: `57b8363b814821dc9d47aa4d41f58733519076b2`
- The common language-model split is 90M train, 5M validation and 5M test.
  Source: the `arc-to-god` repo README (search snippet only, not read). Our plan
  uses only the first 10 MB, so this split does not apply directly.

## Starting hyperparameters

Source: nanoGPT `config/train_shakespeare_char.py`, a "miniature
character-level" config meant for debugging on laptops (read). It trains on
Shakespeare, not enwik8, and its model is bigger than ours, so treat it as a
starting point only.

| Setting       | nanoGPT value                                             | Ours (PLAN.md)        |
| ------------- | --------------------------------------------------------- | --------------------- |
| Layers        | 6                                                         | 2                     |
| Heads         | 6                                                         | 4                     |
| `d_model`     | 384                                                       | 128                   |
| Context       | 256                                                       | 256                   |
| Batch size    | 64                                                        | 64                    |
| Dropout       | 0.2                                                       | none                  |
| Learning rate | 1e-3, "baby networks can go a bit higher"                 | 1e-3, constant        |
| Min LR        | 1e-4 (LR / 10)                                            | none                  |
| LR schedule   | 100 warmup steps, then decay to `min_lr` over `max_iters` | none (tried, removed) |
| Adam beta2    | 0.99                                                      | PyTorch default       |
| Steps         | 5000                                                      | 5000                  |

Notes:

- nanoGPT sets `dropout = 0.2` because that dataset is small and it expects
  overfitting. We use none, since a 10 MB slice with a tiny model may not need
  it. We have not measured this.
- Other settings seen only in search snippets, not read: AdamW with weight decay
  0.01 and warmup then cosine decay, in several small enwik8 projects. These
  agree in shape with nanoGPT.

## PyTorch determinism

Source: https://docs.pytorch.org/docs/2.15/notes/randomness.html (read).

- Results are not guaranteed to match across releases, platforms, or CPU versus
  GPU, even with the same seed.
- With `torch.use_deterministic_algorithms(True)`, the fused attention backends
  (flash, efficient) only get a deterministic backward pass with
  `warn_only=False`. With `warn_only=True` they warn and stay nondeterministic.
- The math attention backend is deterministic under the same flag.

## Open

- No source yet for the best model size at 10 MB of training data. We will find
  it by measuring on the GCP node.
