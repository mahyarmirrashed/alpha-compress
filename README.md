# Alpha Compress

A lossless text compressor built from scratch around a small neural network. A
byte-level Transformer predicts the next byte, and an entropy coder turns those
predictions into bits. Decompression is bit-exact and checked against a SHA256.

## Results

First 100 KB of held-out enwik8 (English Wikipedia XML), header included, model
weights (about 2 MB) not counted:

| Method                    | Bits per byte |
| ------------------------- | ------------- |
| zlib 9                    | 3.21          |
| zstd 19                   | 3.02          |
| neural, `overlap` context | 2.22          |

That is about 31% smaller than zlib and 27% smaller than zstd. The cost is
speed: about 0.7 KB/s for `overlap` and 1.1 KB/s for `blocks` on one CPU thread
(measured on 10 KB), against megabytes per second for zlib. Counting the
weights, a 100 KB file does not compress. Decoding is bit-exact on the same
machine and torch build, not across hardware.

## Comment on Speed

The model runs once per byte, and each byte depends on the one before, so a
decoder can't batch. Where the time goes:

1. The model is 89% of a byte's time.
2. 52% of that is not matrix math, mostly torch's per-operation overhead, so the
   cache uses NumPy (1.9 times faster).
3. A GPU doesn't help. Launching its kernels takes about 3 times longer than
   running them.
4. More cores do. In a scratch experiment (not in this repo), 16 workers ran 14
   times faster than one. It is still about 50 times slower than zstd 19.

Going faster means retraining a smaller model or using bigger tokens.

## Usage

Inside `nix develop`:

```
python -m alphacompress train
python -m alphacompress compress INPUT OUTPUT [--coder range|ans] [--scheme sliding|blocks|overlap]
python -m alphacompress decompress INPUT OUTPUT
python -m scripts.bench
```

## Disclaimer

This code was written with heavy consultation and assistance from AI.
