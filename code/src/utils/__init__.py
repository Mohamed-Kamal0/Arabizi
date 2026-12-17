"""Shared I/O, hashing, seeding, and hardware utilities."""
from .io import (
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_text,
    blake2b_64,
    deep_merge,
    discover_cleaned_dataset,
    discover_kaggle_raw_dataset,
    load_config,
    sha256_bytes,
    sha256_file,
    sha256_json,
)
from .seed import capture_rng_state, restore_rng_state, seed_everything
from .hardware import DistContext, cleanup_distributed, detect_hardware, gpu_memory_mb, setup_distributed

__all__ = [
    "atomic_write_json",
    "atomic_write_parquet",
    "atomic_write_text",
    "blake2b_64",
    "deep_merge",
    "discover_cleaned_dataset",
    "discover_kaggle_raw_dataset",
    "load_config",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "capture_rng_state",
    "restore_rng_state",
    "seed_everything",
    "DistContext",
    "cleanup_distributed",
    "detect_hardware",
    "gpu_memory_mb",
    "setup_distributed",
]
