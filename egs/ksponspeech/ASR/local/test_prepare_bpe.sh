#!/usr/bin/env bash
set -euo pipefail

recipe=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/kspon.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
ln -s "$recipe/shared" shared
ln -s "$recipe/local" local
mkdir -p data/fbank

write_cut() {
    gzip > "data/fbank/ksponspeech_cuts_$1.jsonl.gz" <<EOF
{"id":"$1","start":0,"duration":1,"channel":0,"supervisions":[{"id":"$1","recording_id":"$1","start":0,"duration":1,"channel":0,"text":"$2"}],"type":"MonoCut"}
EOF
}

write_cut train "가 나 다 라"
write_cut dev "나 다 라 가"
write_cut eval_clean "다 라 가 나"
write_cut eval_other "라 가 나 다"

# Four syllables, the word boundary and three special tokens.
bash "$recipe/prepare.sh" --stage 5 --stop-stage 5 --vocab-sizes 8
echo "가 나 다 라" | diff -u - data/lang_bpe_8/transcript_words.txt
