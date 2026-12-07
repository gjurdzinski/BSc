#!/bin/bash
# Small end-to-end run of the original pipeline (GloVe/demo50.sh) on a sample corpus.
# Added during the 2026 cleanup. Run it with `make demo`, which starts it inside the
# Docker image with the repository mounted read-only at /src and an output folder at /out.
# It works on a throwaway copy of the code, so nothing in the repository is modified.
set -euo pipefail

SRC=${SRC:-/src}
OUT=${OUT:-/out}
SAMPLE_URL=${SAMPLE_URL:-https://wolnelektury.pl/media/book/txt/pan-tadeusz.txt}
WORK=$(mktemp -d)

# demo50.sh expects ../scripts and ../polimorfologik next to GloVe/
mkdir -p "$WORK/GloVe"
cp -r "$SRC/GloVe/Makefile" "$SRC/GloVe/src" "$SRC/GloVe/eval" "$SRC/GloVe/demo50.sh" "$WORK/GloVe/"
cp -r "$SRC/scripts" "$WORK/"
ln -s "$SRC/polimorfologik" "$WORK/polimorfologik"
cd "$WORK/GloVe"
mkdir -p corpus_and_stuff vectors_50

echo "== Downloading the sample corpus: $SAMPLE_URL"
curl -fsSL "$SAMPLE_URL" -o sample.txt
# Lowercase and strip punctuation, like the Wikipedia corpus used for the thesis.
python - sample.txt corpus_and_stuff/text8 <<'PY'
import io, re, sys
text = io.open(sys.argv[1], encoding='utf-8').read().replace(u'\r', u'')
text = text.split(u'\n-----\n')[0]  # drop the publisher's footer, if any
text = re.sub(u'[^\\w\\s]+', u' ', text.lower(), flags=re.UNICODE)
io.open(sys.argv[2], 'w', encoding='utf-8').write(text)
PY
echo "corpus: $(wc -w < corpus_and_stuff/text8) words"

echo
echo "== Running GloVe/demo50.sh (build, vocabulary, base forms and tagsets, co-occurrences, training)"
./demo50.sh

echo
echo "== Word forms that share one base-form vector (most forms first)"
python - <<'PY'
# -*- coding: utf-8 -*-
import io
from collections import defaultdict
vocab = [l.split(u' ')[0] for l in io.open('corpus_and_stuff/vocab.txt', encoding='utf-8')]
base_forms = [l.rstrip(u'\n') for l in io.open('corpus_and_stuff/base_forms.txt', encoding='utf-8')]
connect = [[int(x) for x in l.split()] for l in open('corpus_and_stuff/connect.txt')]
forms = defaultdict(list)
for word, (bf, ts) in zip(vocab, connect):
    forms[base_forms[bf - 1]].append(word)
top = sorted(forms.items(), key=lambda kv: -len(kv[1]))[:8]
for bf, words in top:
    print((u'  %-12s <- %s' % (bf, u', '.join(words))).encode('utf-8'))
PY

cp corpus_and_stuff/vocab.txt corpus_and_stuff/base_forms.txt corpus_and_stuff/tagsets.txt \
   corpus_and_stuff/connect.txt not_found.txt "$OUT/"
cp vectors_50/*.txt "$OUT/"
echo
echo "== Done. Output files:"
ls -l "$OUT"
