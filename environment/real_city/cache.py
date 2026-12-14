"""
environment/real_city/cache.py
------------------------------
Raw/processed separation and provenance for real-city data.

    data/real_city/<city>/
        raw/osm/          exactly what Overpass returned, never rewritten
        raw/dem/          the source elevation files, never rewritten
        processed/        derived artefacts, keyed by cache identity
        provenance.json   what was fetched, when, from where, and its SHA256

Raw and processed are separate directories because a processed artefact is a
FUNCTION of the raw input plus a policy, and overwriting the input with the
output destroys the only thing that makes a result reproducible. `store_raw`
refuses to overwrite an existing raw file whose content differs.

Filenames are never the identity. A file called `shenzhen.osm.json` says nothing
about which bounding box it covers or when it was queried, and two different
queries produce the same name. The provenance record carries the bbox, the query
text, the timestamp, the endpoint and the SHA256 of the bytes.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["CityCache", "sha256_bytes", "sha256_file", "ProvenanceRecord"]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ProvenanceRecord:
    """One source dataset, described well enough to fetch it again."""

    kind: str                       # "osm" | "dem"
    provider: str
    sha256: str
    detail: dict[str, Any] = field(default_factory=dict)
    retrieved_utc: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                              time.gmtime()))

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "provider": self.provider,
                "sha256": self.sha256, "retrieved_utc": self.retrieved_utc,
                **self.detail}


class CityCache:
    """The on-disk layout for one city."""

    def __init__(self, root: Path | str, city: str) -> None:
        self.root = Path(root) / str(city)
        self.city = str(city)

    # ---- layout -------------------------------------------------------- #
    @property
    def raw_osm(self) -> Path:
        return self.root / "raw" / "osm"

    @property
    def raw_dem(self) -> Path:
        return self.root / "raw" / "dem"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def provenance_path(self) -> Path:
        return self.root / "provenance.json"

    def ensure(self) -> None:
        for path in (self.raw_osm, self.raw_dem, self.processed):
            path.mkdir(parents=True, exist_ok=True)

    # ---- raw ----------------------------------------------------------- #
    def store_raw(self, kind: str, name: str, payload: bytes) -> Path:
        """Write a raw download. Refuses to silently replace different bytes."""
        self.ensure()
        target = (self.raw_osm if kind == "osm" else self.raw_dem) / name
        if target.exists():
            if sha256_file(target) == sha256_bytes(payload):
                return target
            raise FileExistsError(
                f"{target} already exists with different content. Raw downloads "
                "are never overwritten -- use a new name so both remain "
                "reproducible.")
        target.write_bytes(payload)
        return target

    # ---- processed ------------------------------------------------------ #
    def processed_path(self, identity: str, suffix: str) -> Path:
        """A processed artefact's path, keyed by its full cache identity.

        The identity covers extent, CRS, voxel size, both policies and the raw
        source hashes, so changing any of them lands on a different path instead
        of reusing a stale map.
        """
        self.ensure()
        return self.processed / f"{identity[:16]}{suffix}"

    # ---- provenance ----------------------------------------------------- #
    def read_provenance(self) -> dict[str, Any]:
        if not self.provenance_path.exists():
            return {"city": self.city, "sources": []}
        return json.loads(self.provenance_path.read_text(encoding="utf-8"))

    def record_provenance(self, record: ProvenanceRecord) -> dict[str, Any]:
        """Append a source record, replacing any earlier entry with the same hash."""
        self.ensure()
        document = self.read_provenance()
        sources = [s for s in document.get("sources", [])
                   if not (s.get("kind") == record.kind
                           and s.get("sha256") == record.sha256)]
        sources.append(record.as_dict())
        document["city"] = self.city
        document["sources"] = sources
        self.provenance_path.write_text(json.dumps(document, indent=1),
                                        encoding="utf-8")
        return document

    def source_hashes(self) -> dict[str, str]:
        """The hashes that feed cache identity, one per source kind."""
        out: dict[str, str] = {}
        for source in self.read_provenance().get("sources", []):
            kind = str(source.get("kind"))
            out[kind] = str(source.get("sha256", ""))
        return out
