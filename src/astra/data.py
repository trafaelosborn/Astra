"""Validated single-market daily chart input; optional MongoDB adapters."""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

CORE_COLUMNS = ["track_id", "track_name", "artist_names", "date", "rank", "streams"]


def normalize_chart(frame):
    required = {"track_name", "artist_names", "date", "rank", "streams"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing chart columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Chart data is empty")
    df = frame.copy()
    for name in ("track_name", "artist_names"):
        if df[name].isna().any():
            raise ValueError(f"{name} cannot be missing")
        df[name] = df[name].astype(str).str.strip()
        if df[name].eq("").any():
            raise ValueError(f"{name} cannot be blank")
    df["date"] = pd.to_datetime(
        df["date"], format="ISO8601", errors="raise", utc=True
    ).dt.tz_localize(None)
    if df["date"].isna().any() or not df["date"].eq(df["date"].dt.normalize()).all():
        raise ValueError("Dates must be nonmissing daily dates, without a time component")
    for name in ("rank", "streams"):
        df[name] = pd.to_numeric(df[name], errors="raise")
        if not np.isfinite(df[name]).all():
            raise ValueError(f"{name} must be finite")
    if (df["rank"] < 1).any() or (df["rank"] % 1 != 0).any():
        raise ValueError("Ranks must be positive integers")
    if (df["streams"] < 0).any():
        raise ValueError("Streams must be nonnegative")
    df["rank"] = df["rank"].astype(int)
    id_column = "track_id" if "track_id" in df else "uri" if "uri" in df else None
    if id_column:
        if df[id_column].isna().any() or df[id_column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{id_column} must be populated for every observation")
        df["track_id"] = df[id_column].astype(str).str.strip()
    else:
        # Composite identity prevents same-title songs by different artists merging.
        df["track_id"] = [
            "name:" + json.dumps([name, artists], ensure_ascii=False)
            for name, artists in zip(df["track_name"], df["artist_names"])
        ]
    df = df[CORE_COLUMNS].drop_duplicates()
    if df.duplicated(["track_id", "date"]).any():
        raise ValueError("Conflicting observations for the same track and date")
    if df.duplicated(["date", "rank"]).any():
        raise ValueError("Duplicate rank on a date; provide exactly one market/chart")
    for date, day in df.groupby("date"):
        if sorted(day["rank"].tolist()) != list(range(1, len(day) + 1)):
            raise ValueError(f"Chart {date.date()} must contain contiguous ranks starting at 1")
    return df.sort_values(["track_id", "date"]).reset_index(drop=True)


def read_chart_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chart input not found: {path}")
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise ValueError("No CSV files found")
    frames = []
    for file in files:
        df = pd.read_csv(file)
        if "date" not in df:
            match = re.search(r"\d{4}-\d{2}-\d{2}", file.name)
            if not match:
                raise ValueError(f"{file.name}: supply a date column or YYYY-MM-DD filename")
            df["date"] = match.group(0)
        frames.append(df)
    return normalize_chart(pd.concat(frames, ignore_index=True))


def chart_fingerprint(frame):
    canonical = normalize_chart(frame).to_csv(
        index=False, date_format="%Y-%m-%d", lineterminator="\n"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def records_to_chart(records, since=None, until=None):
    """Accept original song/history documents or the new flat observation schema."""
    rows = []
    for record in records:
        artists = record.get("artist_names", "")
        if isinstance(artists, list):
            artists = ", ".join(artists)
        for observation in record.get("history", [record]):
            row = {name: observation.get(name) for name in ("date", "rank", "streams")}
            row.update(track_name=record.get("track_name"), artist_names=artists)
            if record.get("track_id") or record.get("uri"):
                row["track_id"] = record.get("track_id") or record["uri"]
            rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty and (since is not None or until is not None):
        dates = pd.to_datetime(frame["date"], format="ISO8601", errors="raise")
        mask = pd.Series(True, index=frame.index)
        if since is not None:
            mask &= dates >= pd.Timestamp(since)
        if until is not None:
            mask &= dates <= pd.Timestamp(until)
        frame = frame[mask]
    return normalize_chart(frame)


def read_mongo(database="music_database", collection="songs", since=None, until=None):
    from pymongo import MongoClient

    with MongoClient(
        os.getenv("ASTRA_MONGO_URI", "mongodb://localhost:27017/"), serverSelectionTimeoutMS=5000
    ) as client:
        return records_to_chart(client[database][collection].find({}, {"_id": 0}), since, until)


def import_mongo(frame, database="music_database", collection="chart_observations"):
    """Idempotent flat imports into a separate collection, never legacy songs/history."""
    from pymongo import MongoClient, ReplaceOne

    if collection == "songs":
        raise ValueError("Choose a flat observation collection; 'songs' is the legacy schema")
    rows = normalize_chart(frame).copy()
    rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
    operations = [
        ReplaceOne({"track_id": row["track_id"], "date": row["date"]}, row, upsert=True)
        for row in rows.to_dict("records")
    ]
    with MongoClient(
        os.getenv("ASTRA_MONGO_URI", "mongodb://localhost:27017/"), serverSelectionTimeoutMS=5000
    ) as client:
        target = client[database][collection]
        target.create_index([("track_id", 1), ("date", 1)], unique=True)
        result = target.bulk_write(operations, ordered=True)
        return {
            "inserted": result.upserted_count,
            "modified": result.modified_count,
            "matched": result.matched_count,
        }
