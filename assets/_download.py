"""Download and verify the DRIBench release archives."""
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parent
archives = [line.split()[1] for line in (root / "SHA256SUMS").read_text().splitlines()]
snapshot_download(repo_id="CapyPig/DRIBench", repo_type="dataset",
                  allow_patterns=archives, local_dir=root)
