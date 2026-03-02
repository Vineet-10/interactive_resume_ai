from huggingface_hub import HfApi
import os

api = HfApi()

REPO_ID = "Vineet-10/virtual-resume-assistant"
REPO_TYPE = "space"

# Exact files to upload — nothing else
files = [
    "app.py",
    "requirements.txt",
    "README.md",
    "me/summary.txt",
    "me/projects.txt",
    "me/skills.txt",
    "me/linkedin.pdf",
]

print("🚀 Uploading files to Hugging Face Spaces...")

for filepath in files:
    if os.path.exists(filepath):
        print(f"  ⬆️  Uploading {filepath}...")
        api.upload_file(
            path_or_fileobj=filepath,
            path_in_repo=filepath,
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
        )
        print(f"  ✅ Done: {filepath}")
    else:
        print(f"  ⚠️  Skipped (not found): {filepath}")

print("\n✅ All files uploaded. Space is rebuilding.")
print(f"👉 https://huggingface.co/spaces/{REPO_ID}")