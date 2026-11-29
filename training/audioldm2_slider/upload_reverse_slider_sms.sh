#!/bin/bash
# Run locally. Upload and open an SMS shell over one authenticated connection.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
stimuli=${1:-"$HOME/Desktop/code/AudioConceptSlidersExperiment2026/static/stimulis"}
socket_dir=$(mktemp -d /tmp/reverse-slider-ssh.XXXXXXXX)
socket="$socket_dir/sms"
file_list="$socket_dir/stimuli.txt"
cleanup() {
    if [[ -S "$socket" ]]; then
        ssh -S "$socket" -O exit sms >/dev/null 2>&1 || true
    fi
    rm -f "$socket" "$file_list"
    rmdir "$socket_dir"
}
trap cleanup EXIT

python3 - "$stimuli" > "$file_list" <<'PY'
import json
from pathlib import Path
import sys

stimuli = Path(sys.argv[1])
manifest = stimuli / "rms_matched_10s_edits_v1" / "levels.json"
levels = json.loads(manifest.read_text(encoding="utf-8"))
prefix = "/static/stimulis/"


def relative_stimulus(web_path):
    if not web_path.startswith(prefix):
        raise ValueError(f"Unexpected path in {manifest}: {web_path}")
    path = Path(web_path[len(prefix):])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid path in {manifest}: {web_path}")
    return path


edits = {relative_stimulus(path) for path in levels}
originals = {relative_stimulus(entry["reference"]) for entry in levels.values()}
for relative in sorted(edits | originals | {manifest.relative_to(stimuli)}):
    path = stimuli / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    if "\n" in relative.as_posix() or "\r" in relative.as_posix():
        raise ValueError(f"Line break in stimulus path: {path}")
    print(relative.as_posix())
print(f"Staging {len(edits)} edits and {len(originals)} referenced originals on SMS.",
      file=sys.stderr)
PY

ssh -M -S "$socket" -fN -o ControlPersist=no \
    -o ServerAliveInterval=20 -o ServerAliveCountMax=3 sms
remote_shell="ssh -S $socket -o BatchMode=yes"
base=/datasets/expes/etienne.bost
project="$base/training_new/audioldm2_slider"
remote_stimuli="$base/slider_evaluation/stimulis"

ssh -S "$socket" -o BatchMode=yes -T sms "
    set -e
    test -f '$project/generate_all_regime_rank_edits.py' || {
        echo 'Missing the existing AudioLDM2 inference helper under training_new/audioldm2_slider' >&2
        exit 1
    }
    mkdir -p '$remote_stimuli'
"

# Checksums also verify files left behind by the older streaming tar uploader.
if ! rsync -rtLc --partial-dir=.rsync-partial --stats -e "$remote_shell" \
    --files-from="$file_list" "$stimuli/" "sms:$remote_stimuli/"; then
    echo "Stimulus transfer stopped. Rerun this script to resume." >&2
    exit 1
fi

rsync -tc -e "$remote_shell" "$here/reverse_slider_edits.py" \
    "$here/reverse_slider_edits_sms.sbatch" "sms:$project/"

echo "Reverse-edit scripts and stimuli staged."
ssh -S "$socket" -o BatchMode=yes -t sms "
    cd '$project' &&
    exec \"\${SHELL:-/bin/bash}\" -l
"
