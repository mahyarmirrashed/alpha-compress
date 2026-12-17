# AGENTS.md

A minimal, educational lossless neural compressor in Python and PyTorch. A small
causal byte-level model predicts probabilities, and an entropy coder turns them
into a bitstream.

## Read first

1. `PLAN.md`: the phases, decisions and acceptance criteria. Work on one phase
   at a time and do not start the next one unless asked.
2. Sources: when you state a fact from a paper or library docs, say where it
   came from, and do not state unverified numbers as facts.

## Core invariant

**Decompression is 100% bit-exact.** `SHA256(original) == SHA256(decoded)`, for
every input, always. Any change to `alphacompress/codec/` or
`alphacompress/models/` must pass the round-trip tests before you call it done.
A better compression ratio never justifies a broken round trip.

## Determinism rules

- The decoder must compute the same probabilities as the encoder, bit for bit.
- Encoder and decoder call one shared function to get probabilities. Never write
  a separate "fast" path for one side only (for example a batched encoder and a
  step-by-step decoder). Different shapes give different floats.
- Call `torch.use_deterministic_algorithms(True)`, set fixed seeds, use
  `float32`, run the codec on CPU with `torch.inference_mode()`, and set
  `torch.set_num_threads(1)` for codec inference. The CLI sets the deterministic
  flag once for every command. The codec commands set the thread count. Code
  that calls the library without the CLI must set them itself.
- Never pass floats to the entropy coder. Quantize to integer frequencies that
  sum to exactly 2^16, with a minimum of 1 per symbol, and give the coder only
  those.
- Guaranteed determinism is for the same machine, device, torch build and
  weights. The header stores a hash of the weights so a mismatch fails loudly.
  Do not claim more.
- Training may be non-bit-exact between machines. Only inference and coding must
  be exact.
- Any new optimization (KV-cache, lower precision) needs a test showing the
  encoder and decoder use the same path and the round trip is exact. If it
  changes the quantized probabilities compared with the previous path, bump the
  container `VERSION` and record it in `PLAN.md`.

## Project structure

- `alphacompress/codec/`: quantization, entropy coding, container format. No
  model code.
- `alphacompress/models/`: the predictor and training. No bitstream code.
- `alphacompress/cli.py`: thin Typer wrappers that call plain functions.
- Tests sit next to the code they test, as `*_test.py` files (like Go). There is
  no `tests/` directory.
- `scripts/`: data download and benchmarks. Scripts call the package and hold no
  codec logic.
- `data/`, `runs/` and model checkpoints are gitignored.
- The codec depends on the model only through a `prob_fn` interface, so a model
  can be swapped without touching the coder.
- `pyproject.toml` has no `[build-system]` on purpose. We are not packaging yet.

## Environment

- Run everything inside `nix develop`. The agent shell is already inside it, so
  call `pytest`, `ruff`, `basedpyright` and the rest directly. Do not wrap
  commands in `nix develop --command`. Dependencies come from `flake.nix`, not
  from `pyproject.toml`. Keep the two lists in sync.
- Ask before adding a dependency, and before running `nix` commands that change
  the flake or the lockfile. `constriction` is already in the dev shell.
- Keep dependencies light: numpy, torch, typer, one entropy coding library,
  pytest. `zstandard` is approved, for benchmarks only. `constriction` comes
  from our own `packages/constriction.nix`, wired into `flake.nix` with
  `callPackage`, once per Python (3.12 and the `cuda` shell). A flake only sees
  git-tracked files, so a new file in `packages/` needs `git add -N` before
  `nix develop` finds it. Ask the user.
- `flake.nix` pins basedpyright through the `nixpkgs-basedpyright` input. Use
  `# pyright: ignore[...]` only for that version.
- If `python`, `pytest` or `ruff` are missing, the shell is not inside
  `nix develop`. Tell the user.
- `cli.py` must not import `click`. The `cuda` shell has Typer 0.27.2 and no
  `click`, and the Mac shell has Typer 0.19.2 with `click`. Test the CLI on both
  shells after changing it.
- `constriction.stream` is an attribute, not an importable submodule. Use
  `constriction.stream.queue...`. Our stubs are in `typings/constriction/`.
- Run the code with `python -m alphacompress <command>` from the repo root.
- Lefthook runs `ruff format --check`, `ruff check` and `basedpyright` on staged
  Python files before each commit. Pytest is not hooked in. Run it by hand.
- Prettier is available but not hooked in. `.prettierrc` wraps markdown prose,
  so run `prettier --write` on markdown files you edit.

## Code style

- Strict type hints on every function, and basedpyright strict must pass. Use
  `npt.NDArray[...]` for arrays.
- Names say what a thing holds or does. A quantized table is `frequencies`, not
  `probs`.
- Own-line comments are short step labels with no period, like
  `# Predict logits`. End-of-line comments are short lowercase fragments.
- Docstrings only say what the signature cannot, such as a sign convention or a
  unit. No module docstrings.
- `__init__.py` files are empty, except `codec/coder/__init__.py`,
  `codec/container/__init__.py` and `models/context/__init__.py`, which
  re-export the public names through `__all__`. The first also holds the
  `CODERS` registry, and the last the `SCHEMES` registry.
- Torch typing for the strict checker:
  - `nn.Module` subclasses are `@final`, and each attribute is annotated where
    it is assigned in `__init__`, not at the class level.
  - Put the repeated torch-stub ignores in one file-level comment at the top of
    the file, instead of on each line:
    `# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false`.
  - Calling a submodule returns `Any`. Assign it to an annotated variable.
  - Use `torch.nn.functional`, not `torch.relu`.
- Keep functions short, with blank lines between steps, one step per line with a
  named variable. Avoid expressions the formatter wraps over several lines. A
  loop with an annotated list reads better than a wrapped comprehension.
- A function has one job. A function that only calls single-purpose functions in
  order is fine, with a general name. Inline wrappers around one call or lookup,
  and small steps that do not need a name, with a comment instead.
- Functions in alphabetical order: public first, then private helpers. Private
  classes go at the top. Options after the main arguments are keyword-only.
- In `__init__`, assign the constructor arguments first, in signature order,
  then the internal state.
- Names say what a thing holds, such as `last_possible_start_index`, not
  `last_start`. The same value keeps the same name across functions. Config
  fields say what they count, grouped under short labels like `# Training`, in
  data-flow order. Data holders with behavior are frozen dataclasses.
- Define a number once and build the rest from it, one constant per idea
  (`IDENTIFIER_SIZE`). Tests import such constants (`HEADER_SIZE`, `MAGIC`)
  instead of repeating `81` or `b"ACMP"`.
- Strict basedpyright: use `.item(k)` for single cells and `_ =` for unused call
  results. Use `len()`, `int()` and `np.sum`, not `.shape[0]` and `.sum()`.
- Log lines and CLI output are lowercase fragments. Call held-out data
  "validation". Keep docs, docstrings and comments short.

## Workflow and testing

- Before finishing any task, run `ruff format`, `ruff check`, `basedpyright` and
  `pytest -q -m "not slow"`, and fix what they report. Do not assume a fix
  worked. Run the slow tests only for a codec change or when asked.
- Every codec change needs these tests to pass:
  - round trip with SHA256 comparison,
  - empty input,
  - a single byte,
  - all 256 byte values,
  - repetitive input (for example `b"a" * 100_000`),
  - random bytes (seeded),
  - the same input compressed twice gives identical output.
- Shared fixtures go in `alphacompress/conftest.py`. Test helpers are private,
  with a leading underscore, and sit below the tests. Round-trip cases are
  parametrized. Order tests logically, not alphabetically: the boundary first
  (bad arguments are rejected before any work), then what the code does. Do not
  reorder `train_test.py` or `quantize_test.py` unasked.
- Do not write tests that cannot fail, that repeat what a library or another
  test already checks, or that need machinery such as module-level state or
  recorder helpers. No loops with `try`/`except` inside a test.
- Keep tests fast. Use tiny models and short inputs in unit tests. Mark slow
  tests, such as a 1 MB round trip, with `@pytest.mark.slow`.
- Do not write tests with guessed numbers. Measure first, then assert.
- Report measured numbers only. Say what you ran and what you did not.
- When a milestone is done, update `PLAN.md` in the same change:
  - mark the phase `(done)` in its heading,
  - fill in the real numbers in the Results table,
  - move answered items out of Open questions,
  - record any decision that changed.
- Do not start the next phase until the user approves.

## Working rules

- Keep everything simple and minimal. Add options only when they are needed.
- Do not commit, stage or push unless asked. Suggest commit messages with the
  `commit-message` skill, one logical change per commit, no "and" in a subject.
  When asked to stage hunks, let the user commit, and build each commit from the
  old code so it passes the hook on its own.
- A question is a question: answer it and change nothing. For "should we...",
  give an opinion and the proposed code, and apply it once the user says yes.
  Say plainly when a change is not worth it.
- The user comes from vision work (UNet), not language models. For an ML idea,
  give the intuition first, one idea at a time, and check it landed. Say what
  you did not verify, and tag any ML explanation you did not check against a
  source. Cross-entropy in one line: the bits per byte you would spend if you
  compressed with the model's probabilities. Look for a source before choosing a
  hyperparameter.
- Keep answers short, with the context needed and no more.
- Read files with the read tool, not `cat` or `sed`. Do not write to `/tmp`. Do
  not prefix commands with `cd`, and do not run `nix eval` (use `nix develop`
  and read its errors).
- Say exactly what a command will do before it runs, and ask before commands
  that change the environment, such as `nix flake lock` or a new dependency.
  Read `git diff --staged` before building scratch copies.
- `rm -rf` is blocked. Delete specific files with plain `rm`, and say which
  files and why.
- Do not run measurements, training or the real model on the Mac without asking.
  The Mac runs unit tests and the codec on tiny models. Ask before creating,
  stopping or deleting cloud resources (`PROVISIONING.md`).
- Read the log of a background job within a minute of starting it. Run the check
  before saying a fix worked.
- Keep stray files out of the repo root, and name configs by what they hold.
