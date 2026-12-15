"""Build the offline CS 5470 submission from committed main and the original analysis ZIP."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_SHA256 = "207e403fc1f23b4b2dcae085a1e82ece082e40ec6f1a09066f0b75d74ee2ca46"
INPUTS = (
    "setup4_full_predictions.tar.gz",
    "reduced-20261205T211625Z.tar.gz",
    "tool-lora-completed-20261205T182722Z.tar.gz",
    "tool-lora-retrieval-62701122.tar.gz",
    "tool-lora-overnight-20261205T234746Z.tar.gz",
    "tool-lora-overnight-20261206T014432Z.tar.gz",
    "setup4-training-provenance-20261206T014618Z.tar.gz",
    "farhan-prior-official-20261206T014705Z.tar.gz",
)
FARHAN = {
    "farhan/validation-continuation": "24589479ead64fa02ad85ec7be35b286192f5944",
    "farhan/extended-continuation": "8372210057b70f311a2b730526d06a04de5bd8a5",
    "farhan/extended-recovery": "95fcf68c36fdd2aa2554328ce2b8abde4a34876c",
    "farhan/best-official-evaluation": "2e0a84dc4fd1da5b0554be8fa5388f34d6c3d264",
    "farhan/final-evaluation": "0d8dfe78ead94810497b69b2780469f69b0b1510",
}


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_zip", type=Path, help="original tool-lora-poster-final-20261206.zip")
    args = parser.parse_args()
    commit = git("rev-parse", "refs/heads/main")
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--untracked-files=no"):
        parser.error("build from a clean checkout of the submission commit on main")

    with args.analysis_zip.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ANALYSIS_SHA256:
            parser.error("the analysis ZIP does not match the recorded December 6 SHA-256")
        destination = ROOT / "submission-outputs" / commit
        destination.mkdir(parents=True, exist_ok=True)
        with ZipFile(source) as inputs, tempfile.TemporaryDirectory(dir=destination) as tmp:
            stage = Path(tmp)
            archive = stage / "tool-lora-submission.zip"
            bundle = stage / "tool-lora-submission-code.bundle"
            bare = stage / "history.git"
            refs = {f"refs/heads/{name}": sha for name, sha in {"main": commit, **FARHAN}.items()}
            git("init", "--quiet", "--bare", bare)
            git("fetch", "--quiet", "--no-tags", ROOT, *(f"{sha}:{ref}" for ref, sha in refs.items()), cwd=bare)
            git("bundle", "create", bundle, *refs, cwd=bare)
            heads = set(git("bundle", "list-heads", bundle).splitlines())
            if heads != {f"{sha} {ref}" for ref, sha in refs.items()}:
                raise ValueError("bundle does not contain the six pinned branches")

            # git archive retains executable modes and excludes every untracked workstation file.
            git("archive", "--format=zip", "-o", archive, commit)
            with ZipFile(archive, "a") as output:
                extra = {*INPUTS, bundle.name, "COMMIT.txt", "SHA256SUMS"}
                if extra.intersection(output.namelist()):
                    raise ValueError("release-only filenames collide with the committed tree")
                stamp = output.infolist()[0].date_time
                for name in INPUTS:
                    output.writestr(ZipInfo(name, stamp), inputs.read(name))
                output.writestr(ZipInfo(bundle.name, stamp), bundle.read_bytes())
                output.writestr(ZipInfo("COMMIT.txt", stamp), commit + "\n")
                sums = []
                for entry in sorted(output.infolist(), key=lambda item: item.filename):
                    if not entry.is_dir():
                        with output.open(entry) as member:
                            sums.append(f"{hashlib.file_digest(member, 'sha256').hexdigest()}  {entry.filename}\n")
                output.writestr(ZipInfo("SHA256SUMS", stamp), "".join(sums))
            archive.replace(destination / archive.name)
            print(destination / archive.name)


if __name__ == "__main__":
    main()
