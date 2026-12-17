# Plan

Build a minimal, educational lossless neural compressor from scratch. A small
causal byte-level model predicts the next byte, and an entropy coder turns those
predictions into a bitstream. The goal is to understand the idea (compression =
prediction), not to beat state of the art.

Phases 0 to 4 are done. The user has not asked for another. Work on one phase at
a time.

## Decisions

- Keep everything simple and minimal. Add options only when needed, but design
  the code so adding them needs little refactoring.
- Python 3.12 with PyTorch. Dependencies come from `flake.nix`. Run with
  `python -m alphacompress <command>`. Packaging comes later.
- Flat layout, tests next to the code (see Layout).
- **Modality:** raw bytes (alphabet of 256 symbols). No tokenizer.
- **Data:** the first 10 MB of enwik8. The first 9,000,000 bytes are for
  training, and the last 1,000,000 bytes are the validation slice that the model
  never trains on. `scripts/download_enwik8.py` downloads it into the gitignored
  `data/`. Unit tests use tiny sample strings. We watch the validation number
  during training but have not chosen any setting by it. When we start tuning,
  or want a headline number, carve a separate test slice out of the file and
  touch it only at the end.
- **Training:** Adam with PyTorch's defaults and a constant learning rate of
  1e-3, 64 windows of 256 bytes per step, 5,000 steps, seed 0. Batch size and
  step count come from nanoGPT's Shakespeare config (`RESEARCH.md`) and were not
  tuned. A warmup and cosine decay schedule was removed because we had no
  evidence we needed it. It is saved in `runs/learning_rate_schedule.py`
  (gitignored). Add it back only if a run shows a reason.
- **Model:** a small causal Transformer (2 layers, 4 heads, `d_model` 128,
  context 256, 495,488 parameters), trained offline with cross-entropy. The
  model does not adapt while compressing. A Transformer was chosen over a GRU
  because a KV-cache is one of the speedups.
- **Context design:** every window is the start token (256) followed by up to
  255 previous bytes, and the model is trained on 256-token inputs. The codec
  feeds it the same way.
- **Entropy coder:** `constriction` (our own `packages/constriction.nix`,
  0.5.0). `constriction.stream` is an attribute, not an importable submodule.
  Coders are pluggable (see Phase 3). Huffman and Rice coding are not used: they
  spend at least 1 bit per symbol, and our predictions are often very confident.
- **Probabilities cross to the coder as integers.** The softmax is quantized to
  integer frequencies that sum to exactly 2^16, with a minimum of 1 per symbol,
  and the coder sees only these. `constriction` takes floats, so we pass
  `frequencies / 2^16`, which is exact. `Categorical(..., perfect=True)` is
  required. In a probe with a skewed table, `perfect=False` gave one rare symbol
  a larger probability than we asked for, and `perfect=True` matched it.
  `perfect=True` is slower to build. `quantize` gives leftover counts to the
  most likely symbol.
- **Types for `constriction`:** it ships no stubs, and we found none in
  typeshed. Minimal hand-written stubs for the calls we use are in
  `typings/constriction/` (`queue`, `stack` and `model`). Tighten them when we
  use more of the API.
- **Determinism scope:** the decoder must reproduce the encoder's probabilities
  exactly, for the same machine, device, torch build and weights. Cross-hardware
  determinism is a non-goal. The rules are in `AGENTS.md`. The header stores a
  hash of the weights, over the tensors and not the checkpoint file, because the
  same weights saved twice gave different file hashes.
- **Encoder and decoder share one code path** for the probabilities. A batched
  teacher-forced encoder and a step-by-step decoder give slightly different
  floats, and that breaks decoding.
- **Reported size:** compressed bytes with and without model weights. The
  weights (1.98 MB) are a fixed cost, so we say which number is which.
- **Baselines:** `zlib` (level 9) and `zstd` (level 19) on the same slice.
- The codec and local development run on CPU. Training runs on a GCP VM with one
  L4 (`PROVISIONING.md`), where a run took about 81 s. We did not measure CPU
  training time.

## CLI

```
python -m alphacompress compress INPUT OUTPUT [--model PATH] [--coder NAME] [--scheme NAME]
python -m alphacompress decompress INPUT OUTPUT [--model PATH]
python -m alphacompress train [--steps N] [--out PATH]
python -m scripts.bench [--bytes N] [--coder NAME] [--scheme NAME] [--device cpu|cuda] [--skip-baselines]
```

Each command is a thin Typer wrapper that calls a plain function. `cli.py`
exports `DATA_PATH` and `CHECKPOINT_PATH`, and `bench.py` imports them. It
checks `--coder` and `--scheme` itself with `typer.BadParameter`, because it
must not import `click` (`AGENTS.md`).

## Layout

```
alphacompress/
  cli.py          Typer app
  compression.py  compress and decompress: model, scheme, coder and container
  codec/          quantization, coders, container format (no model code)
    coder/        Coder ABC, RangeCoder, AnsCoder, CODERS registry
    container/    header layout, pack and unpack, verification
  models/         the predictor and training (no bitstream code)
    context/      ContextScheme ABC and the SCHEMES registry
    cached_forward.py, checkpoint.py, predict.py, train.py, transformer.py
  conftest.py     shared test fixtures
scripts/          data download, bench.py
typings/          hand-written stubs for constriction
```

`*_test.py` files sit next to the code they test.

## Phases

### 0. Setup (done)

Nix flake, lefthook with ruff and basedpyright, `pyproject.toml`, `.gitignore`
and the notes. `zstandard` (from nixpkgs) and `constriction` (our own package,
built with maturin) are in the dev shell. A real encode and decode round trip
with `constriction` worked on the Mac.

### 1. Entropy coding loop (done)

`codec/quantize.py` turns float probabilities into integer frequencies (sum
2^16, minimum 1) and back to the exact floats the coder takes.
`ProbabilityFunction` (`prob_fn`) maps the symbols so far to a probability
table, and lives in `codec/probability_functions.py` with a uniform and an
order-0 histogram `prob_fn`, so `models/` can import it without bitstream code.
The neural model plugs in through this interface.

Acceptance criteria, all met:

- `decode(encode(x)) == x` for every test input, with SHA256 equal. Tests cover
  empty input, one byte, all 256 byte values, repetitive, random and 1 MB input.
- Uniform coding of `n` bytes costs about `n` bytes.
- The order-0 histogram lands near its empirical entropy.
- Quantized tables sum to 2^16 and have no zero entry.

Measured on the Mac:

- Uniform coding of 10,000 random bytes costs 10,004 bytes.
- The order-0 histogram on a seeded Zipf-like sample of 200,000 bytes is 0.005%
  above its empirical entropy.
- Speed is about 7 s per MB each way with the uniform table. Skewed tables are
  slower, about 58 µs per symbol.

### 2. Causal neural predictor (done)

`models/transformer.py` has a byte embedding, learned positions, causal
self-attention blocks and a 256-way output. `models/train.py` trains with
next-byte cross-entropy on random windows of the training slice and a fixed
seed, saves a checkpoint, and reports bits per byte on the validation slice.
`models/checkpoint.py` loads and saves it. The checkpoint holds
`{"config": ..., "weights": ...}` with CPU tensors. A test checks causality:
changing byte `t` must not change the outputs before `t`.

Acceptance criteria, all met:

- Validation is below 8.0 bpb and below the order-0 histogram: 2.345 bpb.
- The causality test passes.
- The same seed gives the same loss curve on the same machine, on the Mac CPU
  (tiny model) and on the L4 (real model).

Measured on a GCP `g2-standard-4` with one NVIDIA L4:

- Validation was 3.811 bpb at step 250 and 2.345 at step 5,000 (2.359 at step
  4,750), so it was still falling. It is scored on non-overlapping 256-byte
  windows that each start with a start token, so a byte sees less context than
  in the codec. This makes it pessimistic against the codec numbers below. The
  train number in the log is one batch (2.207 at step 5,000) and is noisy.
- The order-0 histogram gave 5.057 bpb on the first 200 KB of the same file. It
  was fit on that sample and its table is not counted. It is our only order-0
  number on English text.
- `torch.use_deterministic_algorithms(True)` did not raise an error on CUDA.
- Three runs with seed 0 gave identical loss logs and bit-identical weights
  (`torch.equal` on every tensor), but checkpoint files with different SHA256
  hashes, so the model id hashes the tensors.
- A run took about 81 s, including starting the Nix shell.
- The checkpoint is `runs/from-vm/model.pt` on the Mac (gitignored), with its
  `train.log`. Its digest is
  `c74bc5ca3635ba605f7ee4c94c0615d38c061b6840f345dc77cb5eb60c24287f`, the same
  on the Mac and on the VM.

### 3. Integration and bitstream format (done)

`models/predict.py` has `make_probability_function(model, scheme)`, which runs
the model under `torch.inference_mode`, sets no global state, and puts the start
token in front of the context. Both coders and the decoder call it.

**Context schemes.** A `ContextScheme` is an ABC in `models/context/`, with a
lowercase `name`, a static `context(prefix, *, context_length)` and a `SCHEMES`
registry. A scheme only chooses which bytes the model sees, so a new one is one
file.

- `sliding`: the last `context_length - 1` bytes, recomputed for every byte.
  This is how the model was trained.
- `blocks`: the context resets every `context_length - 1` bytes, so slots never
  move and a KV-cache works.
- `overlap`: blocks start every half window and span a full window, so the first
  half of each block is already-seen warmup context. The name has to fit the
  8-byte header field, and a test checks that.

Compressed bytes depend on the scheme, so the header stores its name. The
container does not check it, because `codec/` does not import `models/`.
`decompress` looks it up and raises a `ContainerError` for an unknown name.

**Coders.** `codec/coder/` has a private `_base.py` with the `Coder` ABC (static
`encode` and `decode`, and a lowercase `name: ClassVar[str]`) and `build_model`,
which turns a `prob_fn` result into a `constriction` model for every coder.
`_range.py` and `_ans.py` implement it, and `__init__.py` re-exports them and
holds the `CODERS` registry. The header stores the coder name, so a file cannot
be decoded with the wrong coder.

ANS is last-in first-out: the encoder loops from the last position to the first
and pushes with `encode_reverse`, and the decoder runs forward. This works
because `prob_fn(symbols[:i])` depends only on the prefix. We expected a
KV-cache to force the ANS encoder to store every table. It does not: the cache
remembers its tokens and refeeds only what differs, so going backwards refeeds
one token per byte.

**Container.** `codec/container/` has `_format.py` (layout), `_serialize.py`
(`pack` and `unpack`) and `_verify.py` (checks the decoded bytes). All integers
are little endian. The header is 81 bytes (`HEADER_SIZE`). `VERSION` is 3.

| Field        | Size     | Notes                                    |
| ------------ | -------- | ---------------------------------------- |
| magic        | 4 bytes  | `ACMP`                                   |
| version      | 1 byte   | format version                           |
| coder        | 8 bytes  | coder `name`, ASCII, null-padded         |
| scheme       | 8 bytes  | context scheme `name`, same encoding     |
| model id     | 8 bytes  | start of `Transformer.digest()`          |
| length       | 8 bytes  | original length in bytes (little endian) |
| payload size | 8 bytes  | payload length in bytes                  |
| sha256       | 32 bytes | of the original, checked after decoding  |
| checksum     | 4 bytes  | CRC32 of every header field above        |
| payload      | varies   | entropy coder output                     |

The coder, scheme and model id fields share one size, `IDENTIFIER_SIZE` (8
bytes). `Transformer.digest()` is a SHA256 of the config and the tensors.

The decoder rejects, each with a `ContainerError`: a wrong magic, an unknown
version, a header checksum mismatch, an unknown coder, a model id mismatch, a
truncated header or payload, trailing bytes, and a SHA256 or length mismatch
after decoding.

The header checksum exists because the length field is the one value that
nothing else checks before decoding. A corrupted length could make the decoder
run the model for a very long time. Two other fixes did not work. Bounding the
length by the payload size allows about 1,400 symbols per payload byte (our
arithmetic from the quantizer: at most 65,536 - 255 counts for one symbol),
which is days of decoding for a real file. Detecting that the decoder ran out of
data is not reliable, because 50 highly likely symbols encoded to an empty
payload in a probe. The checksum catches accidental corruption of any header
field, which also makes the scheme name safe. It does not stop someone who
builds a file with a huge length and a valid checksum. We do not defend against
that.

**Determinism settings.** The CLI sets
`torch.use_deterministic_algorithms(True)` once, in a Typer callback. `compress`
and `decompress` set one thread. Library callers and most unit tests do not go
through the CLI, so they run without these settings. The CLI tests run
in-process and leave the flag and the thread count set for later tests. We do
not reset them: the thread count cannot be reset, because torch warns when it is
set a second time, and the suite passed without a reset for the flag. The
two-process test goes through the CLI, so it checks the real configuration.

Tests: `codec/container_test.py`, `compression_test.py` (the round trip through
the container), `cli_test.py`, `determinism_test.py` (runs subprocesses),
`codec/coder_test.py`, and `models/` `checkpoint_test.py`, `context_test.py`,
`predict_test.py` and `transformer_test.py`. Run `pytest -q -m "not slow"`. The
six slow tests (the entropy check, a 100 KB repetitive input and a 1 MB random
input, each for both coders) were last run in full before the test tidy-up, and
since then only the entropy test was re-run. We have not recounted the passing
tests since the last full run (109 without the slow ones).

Measured on a GCP `g2-standard-4` VM, with one CPU thread, Python 3.14.10 and
the `cuda` shell, with the Phase 2 checkpoint:

- 2,000 bytes of the validation region, `sliding`: the range coder gave 581
  bytes and ANS 585. Encode and decode each took about 14.5 s, which is about
  7.3 ms per byte. Both round-tripped.
- 100,000 bytes (the first 100 KB of the validation slice), range coder,
  `sliding`: the payload was 27,820 bytes against a theoretical 27,816.9 bytes
  (`sum of -log2 p(x_t)` over the quantized probabilities recorded during the
  encode), which is 0.0113% above. The 81 byte header adds 0.29% of the
  theoretical size (our arithmetic). The SHA256 was equal. This run was made
  before the header checksum existed, so its header was 77 bytes. The payload
  does not depend on the header.
- 20,000 bytes through the CLI in two concurrent `compress` processes: the files
  were byte-identical (5,493 bytes each), and `decompress` restored the input.
  This is the same machine and the same torch build, which is the only guarantee
  we claim.
- Not measured: ANS at 100 KB, `blocks` and `overlap` with the real model in
  this check, other slices.

Acceptance criteria:

- Round trip: met on tiny models for every edge case, both coders and all three
  schemes, and on the real model for 2 KB (both coders) and 100 KB (range).
- Same bytes twice, and across processes: met.
- Corruption: met. Every header byte and every payload bit is covered. A header
  byte is caught by the checksum, and a payload bit by the SHA256 check, or it
  leaves the output unchanged.
- Size within 0.5% of the theoretical cross-entropy: met on the 100 KB slice
  (payload 0.0113% above).
- Same quantized probabilities with each coder: not tested directly. A test
  shows both coders ask for the same contexts, and both use one `build_model`.

### 4. Benchmarking and optimization (done)

**`scripts/bench.py`**, run as `python -m scripts.bench` from the repo root,
prints one table: theoretical and actual bits per byte, the gap, the size with
weights, and encode and decode KB/s, for zlib 9, zstd 19 and every coder and
scheme. `--device cpu|cuda` and the options under CLI narrow it. The default is
20 KB of the validation region for every row, so run it on the VM. The encoder
and the decoder each get a fresh probability function and both record the cost
of each byte, so their speeds are comparable.

**KV-cache.** `models/cached_forward.py` (`CachedForward`, a NumPy forward) is
used by the schemes with `cacheable = True` (`blocks` and `overlap`). `sliding`
recomputes the whole window with torch, because every slot moves. The cache
holds its tokens and feeds one token at a time, so a cache hit and a rebuild
match bit for bit. Tests cover forward order, backward order (the ANS encoder)
and a reset. `torch.erf` computes the gelu, because `scipy` is not in the shell.
Together the torch and then NumPy caches made `blocks` about 5 times faster than
recomputing the window, at the same compressed size (our arithmetic: 0.232 to
1.108 KB/s, measured on 10 KB with two versions of the code).

**The cached path is the definition of `blocks` and `overlap`.** The criterion
is that the encoder and decoder use the same path, which gives the same tables
as a cold start bit for bit. It is not that the cache matches the uncached
probabilities after quantization. On untrained tiny models (windows of 16 and 64
tokens) over 1,500 seeded random bytes, the cached path and a full pass differed
in 5 to 9 quantized tables, one count each (0.3% to 0.6%), and the largest
probability difference was 2.2e-8. An optimization that changes the quantized
tables must bump `VERSION` (`AGENTS.md`). `VERSION` 2 was the torch cache and 3
is the NumPy forward. Files made by `blocks` or `overlap` before the cache may
not decode. The header checksum and the cache are the two changes since version
1, and nothing was released with it.

**Skipped or deferred.** A cheaper quantizer was skipped: `quantize` is 1.4% of
a byte's time. `float16` or int8 weights are deferred and not measured. The
matrix products are memory-bound, so smaller weights might help, but it changes
the compression ratio and nobody has a number.

**Profile of one byte** on the VM (one CPU thread, real model, range coder,
`blocks`, the first 600 validation bytes). The probes ran from stdin, so no
script exists to rerun them.

- Per byte, in microseconds: model and softmax 1,245 (89%), building the
  `Categorical` 133 (9.5%), `quantize` 19 (1.4%), `to_coder_probabilities` 4,
  the coder call 0.6. Total 1,402 (0.713 KB/s). This was the torch cache.
- One cached token through the model took about 1,070 µs, split into matmuls 494
  (48%), attention 138, layer norms 112, embeddings 69, gelu 66, cache write 62,
  head split and merge 66, residual adds 23. The nine matrix multiplies alone
  take 368 µs when nothing else runs. Small ops cost 10 to 30 µs each. The torch
  build on the VM has a high cost per op, and the model is about 100 of them.
- A one-token forward in NumPy with the same weights took 571 µs against 1,088
  µs for torch (1.9 times faster). The largest logit difference was 3.8e-5 over
  200 tokens.
- `use_deterministic_algorithms` is about 5% of a token, and how a cache write
  is done changes little, so torch-level tweaks were not worth making.
- The NumPy matrix products gave bit-identical logits with BLAS forced to 1
  thread, 4 threads, and its default (the same SHA256 over 200 logit rows), at
  about 530 µs per token. That is on this VM and this NumPy build, which is all
  our determinism claim covers.
- On 10 KB of validation with the range coder, the NumPy cache gave the same
  compressed sizes as the torch cache, to the digits printed. Encoding went from
  0.646 to 1.108 KB/s for `blocks` and from 0.385 to 0.695 for `overlap`.
  Decoding went from 0.651 to 1.112 and 0.385 to 0.693. With ANS, `blocks`
  decoding went from 0.647 to 1.104.
- `sliding` on the first 150 bytes: model 2,981 µs of 3,136. This understates
  its steady state, because those contexts are shorter than 255 tokens.

**GPU** (one NVIDIA L4 on a `g2-standard-4`, the first 10,000 validation bytes,
one CPU thread for the Python side; logs in `runs/from-vm-gpu/gpu/`).
`bench.py --device cuda` puts the model on the GPU, and the block schemes then
run the whole window in torch with no cache:

| Scheme (range coder) | GPU encode / decode KB/s | CPU encode / decode KB/s |
| -------------------- | ------------------------ | ------------------------ |
| sliding              | 0.627 / 0.629            | 0.137 / 0.136            |
| blocks               | 0.626 / 0.625            | 1.105 / 1.105 (NumPy)    |
| overlap              | 0.626 / 0.627            | 0.707 / 0.704 (NumPy)    |

- Compressed sizes and theoretical bits matched between the two devices to the
  digits printed, for all six coder and scheme rows. That is a 10 KB run, not a
  table-level comparison.
- The GPU is about 4.6 times faster than the CPU for `sliding` (our division)
  and slower than the NumPy cache for the block schemes. Its speed is the same
  for all schemes, about 1.6 ms per byte, so it does not depend on context
  length.
- For one 256-token forward on the GPU: 1,075 µs to queue 131 kernel launches
  and 374 µs of kernel time. The GPU is busy about a third of the time, and the
  Python thread issuing launches is the limit. One tiny kernel costs about 12 µs
  to queue. A whole `prob_fn` call is about 1,255 µs, of which the copy back is
  about 33 µs.
- 34 of those 131 launches are `fill_`. With
  `use_deterministic_algorithms(True)` torch fills every new tensor, and
  `torch.utils.deterministic.fill_uninitialized_memory = False` took the forward
  from 1,087 µs to 882 µs (19%). Turning the flag off entirely gave 870 µs. Not
  adopted: it would change the global setting the CLI makes, and no test covers
  it.
- GPU and CPU tables are not the same. Over 300 bytes of a tiny model the
  largest probability difference was 1.1e-8, and 2 or 3 quantized tables in 300
  differed by one count. A file made on one device is not guaranteed to decode
  on the other, which matches the same-device rule. The test
  `test_gpu_probabilities_are_close_to_cpu` (skipped without a GPU) checks a
  1.2e-7 bound.
- Not measured: 100 KB on the GPU, a CUDA-graph version, a batched encoder.

**Speed experiments** after the phase closed. All scratch code, in
`runs/from-vm-gpu/exp/` on the Mac (gitignored), none in the codebase. Each
figure is one run on about 10 KB per worker, `blocks` unless noted.

- Parallel segments: `blocks` resets its context every 255 bytes, so a file cut
  at multiples of 255 gives each segment the tables it would have had in one
  stream, and segments can be coded in separate single-threaded processes. On a
  4 vCPU VM (2 physical cores), 1, 2 and 4 workers gave 1.17, 2.30 and 2.81
  KB/s. Four segments cost 4 bytes more than one stream.
- Single-stream changes, measured separately: an own range coder in Python
  integers plus a NumPy softmax (1.17 to 1.57 KB/s, instead of building a
  `Categorical` per byte, which took 133 of about 860 µs), and a rewritten NumPy
  forward that folds each layer norm into the next matrix and writes into
  preallocated buffers (551 to 327 to 255 µs per token). Together they gave 3.08
  KB/s on one stream. Logits differ from the committed forward by up to 3.2e-5,
  so quantized tables, and files, would differ.
- A `g2-standard-32` (16 physical cores, 32 threads, 1 L4) with the fast
  pipeline, encode KB/s by worker count: 1: 3.02, 2: 5.93, 4: 11.85, 8: 23.06,
  16: 42.19, 32: 40.79. Scaling is near linear to 16 workers (14 times one
  worker). 32 workers add nothing, because the extra 16 are hyperthreads. Decode
  is within 4% of encode. The committed pipeline at 16 workers gave 16.7 KB/s,
  so the faster forward and coder add 2.5 times on top of the parallelism.
  `overlap` with the fast pipeline: 13.4 KB/s at 8 workers and 23.1 at 16.
- 102,000 bytes in 16 segments of 25 blocks: `blocks` 42.2 KB/s, payload 28,775
  bytes (2.257 bpb); `overlap` 23.8 KB/s, payload 28,329 (2.222). Each segment
  carries an 8 byte coder tail, 128 bytes in all (0.010 bpb). Without those, the
  figures match the 100 KB rows in the Results table (our arithmetic).
- Building the weights once before forking, so workers read the same physical
  pages, took 16 workers from 42.0 to 44.3 KB/s and 32 workers from 40.9 to 52.8
  KB/s (encode, same payloads). One copy per worker means 32 copies of 1.7 MB,
  more than the 38.5 MB L3, which fits the 32 worker figure, though we did not
  measure cache misses. A worker takes 0.07 s to start.
- Not tested: corrupted input for the own coder, a container with several
  payloads, the behavior for `sliding`, and whether the 16 core scaling holds on
  another machine type.

**Later, none started:**

- Chunked ANS encoding: compute a chunk of tables going forward, then push them
  backwards, so the cache is not rebuilt at every block boundary. Our estimate
  is that it removes the encoder being 1.7 times slower than the decoder.
- Building a `Categorical` takes 133 µs of about 900. No cheap fix is known.
- A NumPy `erf`, so the forward does not call torch for the gelu.
- int8 or `float16` weights, measured against the compression cost.
- Smaller or wider-token models. These need a retrain, and would change what the
  project is.

## Results

First 100,000 bytes of the validation region (the last 1,000,000 bytes of the 10
MB file), on one CPU thread of the GCP VM with the Phase 2 checkpoint:

| Method               | bpb (theoretical) | bpb (actual) | Encode KB/s | Decode KB/s |
| -------------------- | ----------------- | ------------ | ----------- | ----------- |
| zlib 9               | -                 | 3.2112       | 13,351      | 157,628     |
| zstd 19              | -                 | 3.0209       | 2,467       | 428,152     |
| neural range sliding | 2.2253            | 2.2321       | 0.129       | 0.134       |
| neural range blocks  | 2.2463            | 2.2532       | 0.653       | 0.670       |
| neural range overlap | 2.2106            | 2.2174       | 0.384       | 0.392       |
| neural ans blocks    | 2.2463            | 2.2532       | 0.385       | 0.674       |

The neural "actual" figure includes the 81 byte header and not the weights. The
rows come from logs in `runs/phase4/` on the VM, copied to
`runs/from-vm-phase4/` on the Mac. A separate session wrote them with
`scripts/bench.py`, and the logs do not record the command. The speeds are those
of the torch cache: the 100 KB rows were not rerun with the NumPy forward. We
reran the 10 KB `blocks` and `overlap` rows with the current code, and every
neural size column matched `bench_01_kv_cache.log`. The Phase 2 validation score
of 2.345 is a different measurement, because each 256-byte window there starts
fresh.

What the numbers show, for this one slice:

- **Cache speed.** On 10,000 bytes with the range coder, `blocks` went from
  0.232 to 0.657 KB/s encoding and `overlap` from 0.167 to 0.389 with the torch
  cache. That is about 2.8 and 2.3 times (our division of two logged runs). The
  NumPy forward then reached 1.108 and 0.695.
- **Compression.** `overlap` is the smallest neural row, 0.7% below `sliding` in
  theoretical bits (our arithmetic), and `blocks` is the largest. We have not
  explained why `overlap` beats `sliding`.
- **ANS.** It compresses `blocks` to the same size as the range coder. Its
  encoder is about 1.7 times slower than its decoder (0.385 against 0.674 KB/s).
  Our explanation, not tested: the ANS encoder goes backwards, so the cache must
  rebuild a whole block each time it enters one, about twice the feeds per block
  of a forward pass. We do not expect ANS to win on speed here, because the
  model and the Python loop dominate.
- **Baselines.** zstd 19 is about 3.0 bpb, and the best neural row is about 2.2.
  At encoding, the best neural speed (0.653 KB/s) is about 20,000 times slower
  than zlib 9 and about 3,800 times slower than zstd 19, as the logged speeds
  divide. Each baseline speed is one run on 100 KB, so treat them as rough. The
  neural rows exclude the weights.

## Open questions

- How long does training take on CPU? The L4 takes about 81 s. Not measured on
  CPU.
- Is the model big enough? Validation was still falling at step 5,000, and we
  tried one size.
- Can `sliding` use a cache? Position embeddings are absolute, so once the
  window is full and slides by one byte, every byte moves to a new position and
  its cached keys and values are stale. `blocks` and `overlap` avoid this by not
  sliding. Keeping `sliding` would need a different position encoding and a
  retrain. Not researched.
- How to count the weights fairly in the headline compression ratio.
- Speed. `sliding` costs about 7.6 ms per byte on one thread, so 100 KB takes
  about 12.7 minutes each way. `blocks` with the NumPy cache costs about 0.9 ms
  (1 ÷ 1.108 KB/s). Getting much faster than that needs a retrain: a smaller
  model, or tokens bigger than a byte.
- Prequential learning (the model updates its weights as it codes) does not fit
  `ContextScheme`, because a prediction depends on the earlier updates and not
  just on the prefix. The ANS encoder would have to run forward and store every
  table, and the updates would have to be bit-exact. Not designed.

## Known gaps

- Rerun the 100 KB rows of the Results table with the NumPy forward if current
  speeds matter.
- ANS on the real model is measured at 100 KB for `blocks` only. `overlap` and
  `sliding` are not measured at 100 KB with ANS, and `sliding` is not measured
  below 2 KB.
- `runs/phase4/lowprecision_probe.py` on the VM was written by another session
  and has no logged result. Do not quote one.
- `scripts/download_enwik8.py` has its own copy of the data path. `cli.py`
  exports `DATA_PATH`.
- The order-0 histogram on English text was measured on a 200 KB sample fit on
  itself (5.057 bpb), not on a held-out slice.
- `train_test.py` and `quantize_test.py` predate Phase 3. They have not had the
  review the other test files had.
- `train.py` review items the user has not decided:
  - `START_TOKEN` doubles as the output size (256). A `BYTE_COUNT` constant
    would fix the naming.
  - The `train` log line shows one batch's loss, so it is noisy.
  - The final validation runs twice when `steps` is a multiple of
    `evaluation_interval`.
  - `evaluation_interval` counts steps. `steps_per_evaluation` would follow the
    naming rule.
  - `_evaluate` also uses `config.batch_size`, which is a training setting.
  - The validation size is in bytes. The user asked whether it should be a
    percentage. I argued for bytes, and they did not decide.
  - `_evaluate` and `save_checkpoint` have not had a line-by-line pass.
  - `_Attention` has class-level attribute annotations, while `_Block` and
    `Transformer` annotate inline in `__init__`.
