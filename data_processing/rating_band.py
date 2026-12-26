"""Split an existing packed training set by target focal-player rating and time."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data_processing.pack import ROW, readbin


def _stamp(text):
    value = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(value.timestamp())


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def prepare_rating_band(source, output, rating_low=500, rating_high=1000,
                        validation_start="2025-10-01", validation_end="2025-11-01",
                        chunk_size=250_000, blocked_game_ids=None):
    """Write a band-filtered temporal train/validation split without API calls."""
    source = Path(source)
    output = Path(output)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not 0 <= int(rating_low) < int(rating_high):
        raise ValueError("rating band must be a nonempty half-open interval")
    valid_start = _stamp(validation_start)
    valid_end = _stamp(validation_end)
    if valid_start >= valid_end:
        raise ValueError("validation interval must have positive duration")
    blocked_path = Path(blocked_game_ids) if blocked_game_ids else None
    blocked = np.empty(0, dtype=np.int64)
    if blocked_path:
        if not blocked_path.is_file() or blocked_path.stat().st_size % np.dtype("<i8").itemsize:
            raise ValueError("blocked game ID file must be a packed int64 file")
        blocked = np.fromfile(blocked_path, dtype="<i8")
        blocked = np.unique(blocked)
    blocked_sha = _sha256(blocked_path) if blocked_path else None
    if output.exists():
        manifest = output / "manifest.json"
        if manifest.is_file():
            prior = json.loads(manifest.read_text(encoding="utf-8"))
            if (prior.get("source_sha256") == _sha256(source) and
                    prior.get("rating_band") == [int(rating_low), int(rating_high)] and
                    prior.get("validation_start") == validation_start and
                    prior.get("validation_end") == validation_end and
                    prior.get("blocked_game_ids_sha256") == blocked_sha):
                for name, metadata in prior["files"].items():
                    path = output / name
                    if not path.is_file() or _sha256(path) != metadata["sha256"]:
                        raise ValueError("cached rating-band pack hash mismatch: " + name)
                return prior
        raise FileExistsError("rating-band output exists with different or incomplete contents: " + str(output))

    output.mkdir(parents=True)
    train_tmp = output / "train.bin.part"
    valid_tmp = output / "valid.bin.part"
    train_games, valid_games = set(), set()
    train_players, valid_players = set(), set()
    counts = {"train": 0, "validation": 0}
    labels = {"train": np.zeros(3, dtype=np.int64), "validation": np.zeros(3, dtype=np.int64)}

    data = readbin(source)
    if len(data) == 0:
        raise ValueError("source training pack is empty")
    with train_tmp.open("wb") as train_handle, valid_tmp.open("wb") as valid_handle:
        for start in range(0, len(data), int(chunk_size)):
            chunk = data[start:start + int(chunk_size)]
            rating = chunk["r"]
            target_time = chunk["t"]
            in_band = (rating >= int(rating_low)) & (rating < int(rating_high))
            if blocked.size:
                positions = np.searchsorted(blocked, chunk["g"])
                clipped = np.minimum(positions, len(blocked) - 1)
                blocked_mask = (positions < len(blocked)) & (blocked[clipped] == chunk["g"])
                in_band &= ~blocked_mask
            train_mask = in_band & (target_time < valid_start)
            valid_mask = in_band & (target_time >= valid_start) & (target_time < valid_end)

            for name, mask, handle, game_ids, player_ids in (
                ("train", train_mask, train_handle, train_games, train_players),
                ("validation", valid_mask, valid_handle, valid_games, valid_players),
            ):
                if not mask.any():
                    continue
                rows = chunk[mask]
                if not np.all(rows["x"][:, 15, 2:5] == 0):
                    raise ValueError(name + ": target outcome is not masked")
                history = rows["x"][:, :15, 2:5]
                if not np.all(history.sum(axis=2) == 1):
                    raise ValueError(name + ": historical outcomes are not one-hot")
                if not np.isin(rows["y"], (0, 1, 2)).all():
                    raise ValueError(name + ": invalid W/D/L labels")
                rows.tofile(handle)
                counts[name] += len(rows)
                labels[name] += np.bincount(rows["y"], minlength=3)
                game_ids.update(map(int, np.unique(rows["g"])))
                player_ids.update(map(int, np.unique(rows["pid"])))

    if not counts["train"] or not counts["validation"]:
        raise ValueError("rating band has no train or validation samples")
    overlap = train_games.intersection(valid_games)
    if overlap:
        raise ValueError("target games cross the temporal split: " + str(len(overlap)))

    train_path = output / "train.bin"
    valid_path = output / "valid.bin"
    os.replace(train_tmp, train_path)
    os.replace(valid_tmp, valid_path)
    manifest = {
        "schema": "rating_band_pack_v1",
        "rating_band": [int(rating_low), int(rating_high)],
        "band_rule": "lower inclusive, upper exclusive",
        "validation_start": validation_start,
        "validation_end": validation_end,
        "source_path": str(source),
        "source_sha256": _sha256(source),
        "target_rating_field": "focal player's pre-target rating proxy r",
        "rating_policy": "mixed_rating_proxy_v1",
        "blocked_game_ids_sha256": blocked_sha,
        "blocked_game_ids_count": int(len(blocked)),
        "train": {"views": counts["train"], "games": len(train_games),
                  "players": len(train_players), "labels_wdl": labels["train"].tolist()},
        "validation": {"views": counts["validation"], "games": len(valid_games),
                       "players": len(valid_players), "labels_wdl": labels["validation"].tolist()},
        "target_game_overlap": 0,
        "files": {
            "train.bin": {"bytes": train_path.stat().st_size, "sha256": _sha256(train_path)},
            "valid.bin": {"bytes": valid_path.stat().st_size, "sha256": _sha256(valid_path)},
        },
    }
    _atomic_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rating-low", type=int, default=500)
    parser.add_argument("--rating-high", type=int, default=1000)
    parser.add_argument("--validation-start", default="2025-10-01")
    parser.add_argument("--validation-end", default="2025-11-01")
    parser.add_argument("--blocked-game-ids", type=Path,
        help="optional packed little-endian int64 IDs to exclude as target games")
    args = parser.parse_args()
    result = prepare_rating_band(args.source, args.out, args.rating_low,
        args.rating_high, args.validation_start, args.validation_end,
        blocked_game_ids=args.blocked_game_ids)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
