#!/bin/bash

CORPUS=corpus_and_stuff/text8
VOCAB_FILE=corpus_and_stuff/vocab.txt
COOCCURRENCE_FILE=corpus_and_stuff/cooccurrence.bin
COOCCURRENCE_SHUF_FILE=corpus_and_stuff/cooccurrence.shuf.bin
BUILDDIR=build
SAVE_FILE=vectors/vectors_fake
VERBOSE=2
MEMORY=4.0
VOCAB_MIN_COUNT=5
VECTOR_SIZE=100
MAX_ITER=50
WINDOW_SIZE=10
BINARY=2
NUM_THREADS=12
X_MAX=100
BASE_FORMS_FILE=corpus_and_stuff/base_forms_fake.txt
TAGSETS_FILE=corpus_and_stuff/tagsets_fake.txt
CONNECT_FILE=corpus_and_stuff/connect_fake.txt

echo "$ $BUILDDIR/glove -save-file $SAVE_FILE -threads $NUM_THREADS -input-file $COOCCURRENCE_SHUF_FILE -x-max $X_MAX -iter $MAX_ITER -vector-size $VECTOR_SIZE -binary $BINARY -vocab-file $VOCAB_FILE -base-forms-file $BASE_FORMS_FILE -tagsets-file $TAGSETS_FILE -connect-file $CONNECT_FILE -verbose $VERBOSE -debug 1"
$BUILDDIR/glove -save-file $SAVE_FILE -threads $NUM_THREADS -input-file $COOCCURRENCE_SHUF_FILE -x-max $X_MAX -iter $MAX_ITER -vector-size $VECTOR_SIZE -binary $BINARY -vocab-file $VOCAB_FILE -base-forms-file $BASE_FORMS_FILE -tagsets-file $TAGSETS_FILE -connect-file $CONNECT_FILE -verbose $VERBOSE -debug 1

