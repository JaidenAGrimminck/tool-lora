"""Optional memory limits for dataset preparation; defaults preserve upstream settings."""
import os


def _limit(variable: str, default: int) -> int:
    raw = os.environ.get(variable)
    if raw is None:
        return default
    cap = int(raw)
    if cap < 1:
        raise ValueError(variable + " must be positive")
    return min(default, cap)


def workers(default: int) -> int:
    return _limit("D2L_PREPROCESS_WORKERS", default)


def batch_size(default: int) -> int:
    return _limit("D2L_PREPROCESS_BATCH_SIZE", default)


def writer_batch_size() -> int:
    return _limit("D2L_PREPROCESS_WRITER_BATCH_SIZE", 1000)
