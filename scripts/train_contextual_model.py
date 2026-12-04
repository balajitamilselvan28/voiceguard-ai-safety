"""Rebuild the bundled contextual model from the committed synthetic corpus."""

from __future__ import annotations

import json

from voiceguard.contextual.training import train_artifact

if __name__ == "__main__":
    print(json.dumps(train_artifact(), indent=2, sort_keys=True))
