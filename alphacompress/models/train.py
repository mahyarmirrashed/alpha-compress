# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor

from alphacompress.models.transformer import START_TOKEN, Transformer, TransformerConfig


@dataclass(frozen=True)
class TrainConfig:
    # Data
    validation_bytes: int = 1_000_000

    # Model
    model: TransformerConfig = field(default_factory=TransformerConfig)

    # Training
    seed: int = 0
    steps: int = 5_000
    batch_size: int = 64
    device: str = "cpu"

    # Evaluation
    evaluation_interval: int = 250


@dataclass(frozen=True)
class TrainResult:
    model: Transformer
    training_bits_per_byte: list[float]
    validation_bits_per_byte: float


def save_checkpoint(model: Transformer, path: Path) -> None:
    weights: dict[str, Tensor] = {}
    for name, value in model.state_dict().items():
        weights[name] = value.cpu()

    checkpoint = {"config": dataclasses.asdict(model.config), "weights": weights}

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def train(config: TrainConfig, data: npt.NDArray[np.uint8]) -> TrainResult:
    torch.use_deterministic_algorithms(True)
    _ = torch.manual_seed(config.seed)
    generator = np.random.default_rng(config.seed)

    split = len(data) - config.validation_bytes
    training_data = data[:split]
    validation_data = data[split:]

    model = Transformer(config.model).to(config.device)
    optimizer = torch.optim.Adam(model.parameters())

    window_count = config.batch_size
    window_length = config.model.context_length

    training_bits_per_byte: list[float] = []
    for step in range(config.steps):
        batch = _random_windows(training_data, generator, window_count, window_length)
        loss = _forward_pass(model, batch, config.device)

        optimizer.zero_grad()
        _ = loss.backward()
        _ = optimizer.step()  # pyright: ignore[reportUnknownVariableType]

        bits_per_byte = loss.item() / math.log(2)
        training_bits_per_byte.append(bits_per_byte)

        if (step + 1) % config.evaluation_interval == 0:
            validation = _evaluate(model, validation_data, config)
            print(
                f"step {step + 1}: train {bits_per_byte:.3f} bpb, validation {validation:.3f} bpb"
            )

    validation_bits_per_byte = _evaluate(model, validation_data, config)
    return TrainResult(model, training_bits_per_byte, validation_bits_per_byte)


def _evaluate(
    model: Transformer, validation_data: npt.NDArray[np.uint8], config: TrainConfig
) -> float:
    """Scores non-overlapping windows, so each byte sees less context than in the codec."""
    window_length = config.model.context_length
    window_count = len(validation_data) // window_length
    usable_bytes = window_count * window_length
    windows = validation_data[:usable_bytes].reshape(window_count, window_length)

    total_loss = 0.0
    with torch.inference_mode():
        for start in range(0, window_count, config.batch_size):
            batch = windows[start : start + config.batch_size]
            loss = _forward_pass(model, batch, config.device)
            total_loss += loss.item() * len(batch)

    return total_loss / window_count / math.log(2)


def _forward_pass(
    model: Transformer, batch: npt.NDArray[np.uint8], device: str
) -> Tensor:
    """Returns the mean cross-entropy loss in nats."""
    # Convert to tensor
    int_windows = batch.astype(np.int64)
    targets = torch.from_numpy(int_windows).to(device)

    # Shift right with start token
    starts = torch.full((len(targets), 1), START_TOKEN, device=device)
    inputs = torch.cat([starts, targets[:, :-1]], dim=1)

    # Predict logits
    logits: Tensor = model(inputs)

    # Compute cross-entropy loss
    flat_logits = logits.reshape(-1, START_TOKEN)
    return F.cross_entropy(flat_logits, targets.reshape(-1))


def _random_windows(
    training_data: npt.NDArray[np.uint8],
    generator: np.random.Generator,
    window_count: int,
    window_length: int,
) -> npt.NDArray[np.uint8]:
    last_possible_start_index = len(training_data) - window_length
    starts = generator.integers(0, last_possible_start_index + 1, window_count)
    offsets = np.arange(window_length)
    indices = starts[:, None] + offsets
    return training_data[indices]
