"""Exercise deployment branches against a stub, without touching a Cloud project."""

import os
from pathlib import Path
import subprocess
import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "cloud/gemini/deploy.sh"

STUB = """#!/usr/bin/env bash
set -eu
echo "$*" >> "$LOG"
case "$*" in
  *'projects describe'*) echo 123456789;;
  *'services list --enabled'*) if [[ $OLD == yes ]]; then echo cloudscheduler.googleapis.com; fi;;
  *'scheduler jobs list'*) echo projects/test-box/locations/us-central1/jobs/a2n-gemini;;
  *'scheduler jobs describe'*'httpTarget.uri'*) echo "$OLD_URL";;
  *'scheduler jobs describe'*'state'*) if [[ -e $LOG.paused ]]; then echo PAUSED; else echo ENABLED; fi;;
  *'scheduler jobs pause'*) touch "$LOG.paused";;
  *'secrets versions list'*) echo 1;;
  *'storage buckets describe'*) echo 123456789;;
  *'run jobs get-iam-policy'*) if [[ $OLD == yes ]]; then echo serviceAccount:a2n-clock@test-box.iam.gserviceaccount.com; fi;;
  *'run services describe a2n-wake'*) echo https://a2n-wake-123456789.us-central1.run.app;;
  *'run jobs deploy'*|*'run deploy a2n-wake'*)
    for param in "$@"; do
        if [[ "$param" == --source=* ]]; then
            build=${param#--source=}
            [[ $(find "$build" -type f | wc -l) == 4 ]]
            # The uploader owns the staged files, so test -r alone would pass
            # even for 0600 files that the container's UID 65532 cannot read.
            [[ $(stat -c %a "$(dirname "$build")") == 700 ]]
            for file in "$build"/*; do
                [[ $(stat -c %a "$file") == 644 ]] || {
                    echo "Unexpected mode on $(basename "$file")" >&2
                    exit 1
                }
            done
            test -r "$build/gemini_job.py"
            test -r "$build/Dockerfile"
            if [[ "$*" == *'run deploy a2n-wake'* ]]; then
                test ! -e "$build/worker.py"
                test -r "$build/wake.py"
            else
                test -r "$build/worker.py"
            fi
        fi
    done;;
esac
"""


def deploy(tmp_path, mode, old="no", wrong_target=False):
    log = tmp_path / "calls"
    tool = tmp_path / "gcloud"
    tool.write_text(STUB)
    tool.chmod(0o700)
    url = "https://run.googleapis.com/v2/projects/test-box/locations/us-central1/jobs/a2n-gemini:run"
    result = subprocess.run(
        ["bash", str(DEPLOY), "test-box", "test-folder", mode],
        input="\n",
        text=True,
        capture_output=True,
        env=dict(
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            LOG=str(log),
            OLD=old,
            OLD_URL="unrelated" if wrong_target else url,
        ),
    )
    return result, log.read_text()


@pytest.mark.parametrize("mode,old", [("box", "no"), ("box", "yes"), ("manual", "no")])
def test_no_periodic_execution(tmp_path, mode, old):
    result, calls = deploy(tmp_path, mode, old)
    assert result.returncode == 0, result.stderr
    assert "scheduler jobs create" not in calls and "--schedule=" not in calls
    assert "scheduler jobs update" not in calls and "scheduler jobs resume" not in calls
    assert ("scheduler jobs pause" in calls) == (old == "yes")
    assert ("remove-iam-policy-binding" in calls) == (old == "yes")
    assert calls.count("run jobs execute") == 1 and "--args=check" in calls
    if mode == "box":
        deploy_line = next(l for l in calls.splitlines() if "run deploy a2n-wake" in l)
        assert "--min=0" in deploy_line and "--max=1" in deploy_line
        assert "--clear-secrets" in deploy_line and "gemini-key" not in deploy_line
        assert "roles/storage.objectCreator" in calls and "/objects/wake/" in calls
        assert "给 Box 的启动地址" in result.stdout
    else:
        assert "--no-invoker-iam-check" not in calls


def test_unrelated_schedule_never_paused(tmp_path):
    result, calls = deploy(tmp_path, "box", "yes", True)
    assert result.returncode != 0
    assert "scheduler jobs pause" not in calls and "run jobs deploy" not in calls
