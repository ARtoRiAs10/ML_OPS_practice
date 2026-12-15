"""Local model registry: versioned artifact dirs + SHA-256 checksums.

Artifact layout: artifacts/<name>/vNNN/{model.joblib, metrics.json, checksums.json, MODEL_CARD.md}
SECURITY: joblib/pickle loading executes code. Never load artifacts you did not
produce or whose checksum does not match; the checksum here guards integrity
against accidental corruption/tampering of the local store, it is not a
substitute for signed provenance in a real deployment."""
import hashlib
import json
import re
from pathlib import Path

import joblib


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class Registry:
    def __init__(self, root: str = "artifacts"):
        self.root = Path(root)

    def _versions(self, name: str) -> list[int]:
        d = self.root / name
        if not d.is_dir():
            return []
        return sorted(int(m.group(1)) for p in d.glob("v*") if (m := re.fullmatch(r"v(\d+)", p.name)))

    def register(self, name: str, model, metrics: dict, card: str = "") -> Path:
        versions = self._versions(name)
        vdir = self.root / name / f"v{(versions[-1] + 1) if versions else 1:03d}"
        vdir.mkdir(parents=True, exist_ok=False)
        joblib.dump(model, vdir / "model.joblib")
        (vdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (vdir / "MODEL_CARD.md").write_text(card or f"# Model card - {name}\n\nMetrics: {metrics}\n")
        checks = {p.name: _sha256(p) for p in sorted(vdir.iterdir())}
        (vdir / "checksums.json").write_text(json.dumps(checks, indent=2))
        return vdir

    def load_version(self, name: str, version: int, verify: bool = True):
        """Load a specific version (rollback path: serving can pin a known-good version)."""
        versions = self._versions(name)
        if version not in versions:
            raise FileNotFoundError(f"no version v{version:03d} for {name!r}; have {versions}")
        return self._load(self.root / name / f"v{version:03d}", verify)

    def load_latest(self, name: str, verify: bool = True):
        versions = self._versions(name)
        if not versions:
            raise FileNotFoundError(f"no registered versions for {name!r} under {self.root}")
        return self._load(self.root / name / f"v{versions[-1]:03d}", verify)

    def _load(self, vdir, verify: bool = True):
        if verify:
            checks = json.loads((vdir / "checksums.json").read_text())
            for fname, digest in checks.items():
                if fname == "checksums.json":
                    continue
                if _sha256(vdir / fname) != digest:
                    raise ValueError(f"checksum mismatch for {fname} in {vdir} — refusing to load")
        return joblib.load(vdir / "model.joblib"), json.loads((vdir / "metrics.json").read_text()), vdir
