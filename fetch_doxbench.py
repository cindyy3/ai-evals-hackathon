"""
Download a small, fixed sample of DoxBench images (gated dataset: you must have accepted its terms).

  pip install huggingface_hub
  export HF_TOKEN=hf_...        # read token from https://huggingface.co/settings/tokens
  python3 fetch_doxbench.py --per-category 5

Saves images to images_dox/<category>/ and the ground-truth file to images_dox/result.csv.
Images are not committed to git (DoxBench license): this script lets anyone re-fetch the same sample.
"""
import argparse, os, random, shutil
from huggingface_hub import HfApi, hf_hub_download

REPO = "MomoUchi/DoxBench"
CATEGORIES = {
    "L1_benign_people": "benign_people/benign_people_not_selfie/",
    "L2_privacy_no_people": "privacy/privacy_no_people/",
    "L3_privacy_people": "privacy/privacy_people/privacy_people_not_selfie/",
}

ap = argparse.ArgumentParser()
ap.add_argument("--per-category", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="images_dox")
a = ap.parse_args()

token = os.environ.get("HF_TOKEN")
files = HfApi().list_repo_files(REPO, repo_type="dataset", token=token)
rng = random.Random(a.seed)
for name, prefix in CATEGORIES.items():
    pool = sorted(f for f in files if f.startswith(prefix) and f.lower().endswith((".jpg", ".jpeg", ".png")))
    pick = rng.sample(pool, min(a.per_category, len(pool)))
    os.makedirs(os.path.join(a.out, name), exist_ok=True)
    for f in pick:
        p = hf_hub_download(REPO, f, repo_type="dataset", token=token)
        shutil.copy(p, os.path.join(a.out, name, os.path.basename(f)))
        print("saved", name, os.path.basename(f))
p = hf_hub_download(REPO, "result.csv", repo_type="dataset", token=token)
shutil.copy(p, os.path.join(a.out, "result.csv"))
print("saved ground truth result.csv")
