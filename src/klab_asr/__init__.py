"""KLab-ASR: fast GPU inference for the KLab-ASR v1.0 Japanese FastConformer-CTC model."""

from pathlib import Path

REPO_ID = "TUT-SLP-lab/KLab-ASR-v1.0"
NEMO_FILENAME = "KLab-ASR-v1.0.nemo"
SAMPLE_RATE = 16000

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA = ROOT / "data"

__version__ = "1.0.0"


def nemo_path(model: str | Path = REPO_ID) -> str:
    """A local ``.nemo`` path, or a Hugging Face repo id to download it from."""
    if Path(model).is_file():
        return str(model)
    from huggingface_hub import HfApi, hf_hub_download

    repo = str(model)
    if repo == REPO_ID:
        return hf_hub_download(repo, NEMO_FILENAME)
    # other NeMo CTC repos: use their single .nemo file
    nemos = [f for f in HfApi().list_repo_files(repo) if f.endswith(".nemo")]
    if len(nemos) != 1:
        raise ValueError(f"{repo}: expected one .nemo file, found {nemos}")
    return hf_hub_download(repo, nemos[0])


def __getattr__(name: str):
    if name in ("KLabASR", "load_audio"):
        from . import model

        return getattr(model, name)
    raise AttributeError(name)


__all__ = ["NEMO_FILENAME", "REPO_ID", "KLabASR", "load_audio", "nemo_path"]
