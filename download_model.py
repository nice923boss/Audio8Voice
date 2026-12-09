"""Download Audio8 TTS Preview 0.6B (Apache-2.0, by Edge0) from Hugging Face into model/."""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "Edge0/Audio8-TTS-Preview-0.6b"
# The revision decoder.py was tested with; decoder.py calls the model's internal methods.
REVISION = "f07040f3d151f1ba0253bfb92cb2f5dd38b44594"
TARGET = Path(__file__).resolve().parent / "model" / "audio8_tts_0_6B_preview"


def main() -> None:
    print(f"下載 {REPO_ID}（約 2.4 GB）到 {TARGET}")
    snapshot_download(REPO_ID, revision=REVISION, local_dir=TARGET)
    print("下載完成")


if __name__ == "__main__":
    main()
