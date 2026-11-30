"""Automatic snapshot retention manager: keeps latest N snapshots and deletes older ones."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import logging
import re

logger = logging.getLogger(__name__)

_PARQUET_PAIR_RE = re.compile(r"^market_(close|volume)_([0-9a-fA-F]+)\.parquet$")


@dataclass
class SnapshotPruneResult:
    """Summary of kept and deleted snapshots after applying the retention limit."""

    keep_limit: int
    kept_csv: List[str] = field(default_factory=list)
    deleted_csv: List[str] = field(default_factory=list)
    kept_parquet_keys: List[str] = field(default_factory=list)
    deleted_parquet_keys: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def _delete_paths(paths: Sequence[Path], dry_run: bool, errors: List[str]) -> bool:
    """Delete files cleanly without raising if a file is temporarily locked."""
    if dry_run:
        return True
    all_ok = True
    for p in paths:
        try:
            p.unlink(missing_ok=True)
        except OSError as exc:
            all_ok = False
            msg = f"Failed to delete {p}: {exc}"
            errors.append(msg)
            logger.warning(msg)
    return all_ok


def prune_csv_snapshots(
    snapshot_dir: Path,
    keep: int = 5,
    dry_run: bool = False,
) -> Tuple[List[str], List[str], List[str]]:
    """Keep only the newest `keep` CSV snapshots in `snapshot_dir`, deleting older ones."""
    if keep < 0:
        raise ValueError(f"keep must be >= 0, got {keep}")
    if not snapshot_dir.exists():
        return [], [], []

    csv_files = [p for p in snapshot_dir.glob("*.csv") if p.is_file()]
    csv_files.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)

    kept_paths = csv_files[:keep] if keep > 0 else []
    stale_paths = csv_files[keep:] if keep > 0 else csv_files

    kept = [p.name for p in kept_paths]
    deleted: List[str] = []
    errors: List[str] = []
    for p in stale_paths:
        if _delete_paths([p], dry_run=dry_run, errors=errors):
            deleted.append(p.name)

    if deleted and not dry_run:
        logger.info("Pruned %d old CSV snapshot(s): %s", len(deleted), deleted)
    return kept, deleted, errors


def prune_parquet_snapshots(
    cache_dir: Path,
    keep: int = 5,
    active_key: Optional[str] = None,
    dry_run: bool = False,
) -> Tuple[List[str], List[str], List[str]]:
    """Keep only the newest `keep` parquet cache pairs (close + volume) in `cache_dir`."""
    if keep < 0:
        raise ValueError(f"keep must be >= 0, got {keep}")
    if not cache_dir.exists():
        return [], [], []

    groups: Dict[str, List[Path]] = {}
    for p in cache_dir.glob("market_*.parquet"):
        if not p.is_file():
            continue
        match = _PARQUET_PAIR_RE.match(p.name)
        if not match:
            continue
        digest = match.group(2)
        groups.setdefault(digest, []).append(p)

    # Sort each dataset cache group newest-first by mtime_ns; never purge active_key ahead of stale ones
    ranked = sorted(
        groups.items(),
        key=lambda item: (
            1 if (active_key is not None and item[0] == active_key) else 0,
            max(f.stat().st_mtime_ns for f in item[1]),
            item[0],
        ),
        reverse=True,
    )

    kept_groups = ranked[:keep] if keep > 0 else []
    stale_groups = ranked[keep:] if keep > 0 else ranked

    kept_keys = [k for k, _ in kept_groups]
    deleted_keys: List[str] = []
    errors: List[str] = []
    for digest, files in stale_groups:
        if _delete_paths(files, dry_run=dry_run, errors=errors):
            deleted_keys.append(digest)

    if deleted_keys and not dry_run:
        logger.info("Pruned %d old parquet snapshot group(s): %s", len(deleted_keys), deleted_keys)
    return kept_keys, deleted_keys, errors


def prune_all_snapshots(
    cache_dir: Path,
    keep: int = 5,
    snapshot_subdir: str = "snapshots",
    active_key: Optional[str] = None,
    dry_run: bool = False,
) -> SnapshotPruneResult:
    """Enforce retention of the latest `keep` CSV and parquet snapshots automatically."""
    kept_csv, deleted_csv, csv_errors = prune_csv_snapshots(
        snapshot_dir=cache_dir / snapshot_subdir,
        keep=keep,
        dry_run=dry_run,
    )
    kept_pq, deleted_pq, pq_errors = prune_parquet_snapshots(
        cache_dir=cache_dir,
        keep=keep,
        active_key=active_key,
        dry_run=dry_run,
    )
    return SnapshotPruneResult(
        keep_limit=keep,
        kept_csv=kept_csv,
        deleted_csv=deleted_csv,
        kept_parquet_keys=kept_pq,
        deleted_parquet_keys=deleted_pq,
        errors=csv_errors + pq_errors,
    )
