"""Download the Nexar collision dataset from Hugging Face (gated: accept the licence on the dataset
page and log in with `huggingface_hub.login()` first)."""
from huggingface_hub import snapshot_download

from common import DATA

if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    path = snapshot_download("nexar-ai/nexar_collision_prediction", repo_type="dataset", local_dir=str(DATA),
                             max_workers=4)
    print("downloaded to", path)
