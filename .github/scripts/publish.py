"""Submit the tested main revision with the upload token in the Jobs secret store."""
import os
import time

from huggingface_hub import inspect_job, run_job

NAMESPACE = "yexf308"
IMAGE = "ghcr.io/huggingface/kernel-builder-job@sha256:f8247d78943c43bb8ebb5f8e2ee5b56af7d00e929c75dab8f5f323f807179eb4"
BUILD = """
cd /tmp
grep -v -E 'sandbox|filter-syscalls' /etc/nix/nix.conf > nix.conf
printf '%s\\n' 'sandbox = true' 'filter-syscalls = true' 'accept-flake-config = true' >> nix.conf
mv nix.conf /etc/nix/nix.conf
git config --global user.email ci@huggingface.co
git config --global user.name CI
export GIT_LFS_SKIP_SMUDGE=1
git clone "$REPO_URL" kernel
cd kernel
git checkout --detach "$TESTED_SHA"
test "$(git rev-parse HEAD)" = "$TESTED_SHA"
builder_ref=github:huggingface/kernels/c212e38db005a95ef905858bdeca7a3c15b607a4
nix run "$builder_ref#kernel-builder" -- check-config
nix run "$builder_ref#kernel-builder" -- build-and-upload --max-jobs 4 --cores 8
"""


def main():
    url = os.environ["GITHUB_SERVER_URL"] + "/" + os.environ["GITHUB_REPOSITORY"]
    job = run_job(
        image=IMAGE, command=["sh", "-eu", "-c", BUILD], namespace=NAMESPACE, flavor="cpu-xl",
        timeout="6h", env={"REPO_URL": url, "TESTED_SHA": os.environ["GITHUB_SHA"]},
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
    )
    print(f"https://huggingface.co/jobs/{NAMESPACE}/{job.id}", flush=True)
    while True:
        stage = inspect_job(namespace=NAMESPACE, job_id=job.id).status.stage
        if stage == "COMPLETED":
            return
        if stage in {"ERROR", "CANCELED", "DELETED", "FAILED", "TIMEOUT"}:
            raise SystemExit(f"Kernel build ended with {stage}")
        time.sleep(20)


if __name__ == "__main__":
    main()
