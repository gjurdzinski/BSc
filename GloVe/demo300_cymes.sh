#!/bin/bash
set -e

# Makes programs, downloads sample data, trains a GloVe model, and then evaluates it.
# One optional argument can specify the language used for eval script: matlab, octave or [default] python

make

CORPUS=corpus_and_stuff/text8
VOCAB_FILE=corpus_and_stuff/vocab.txt
COOCCURRENCE_FILE=corpus_and_stuff/cooccurrence.bin
COOCCURRENCE_SHUF_FILE=corpus_and_stuff/cooccurrence.shuf.bin
BUILDDIR=build
SAVE_FILE=vectors_300_cymes/vectors
VERBOSE=2
MEMORY=4.0
VOCAB_MIN_COUNT=20
VECTOR_SIZE=300
MAX_ITER=100
WINDOW_SIZE=10
BINARY=0
NUM_THREADS=16
X_MAX=100
BASE_FORMS_FILE=corpus_and_stuff/base_forms.txt
TAGSETS_FILE=corpus_and_stuff/tagsets.txt
CONNECT_FILE=corpus_and_stuff/connect.txt
GET_FORMS_SCRIPT=../scripts/get_forms.py
POLIMORF_FILE=../polimorfologik/polimorfologik-2.1-lowercase.txt


#echo ""
#echo "$ $BUILDDIR/vocab_count -min-count $VOCAB_MIN_COUNT -verbose $VERBOSE < $CORPUS > $VOCAB_FILE"
#$BUILDDIR/vocab_count -min-count $VOCAB_MIN_COUNT -verbose $VERBOSE < $CORPUS > $VOCAB_FILE
#grep -ax '.*' $VOCAB_FILE > temp.txt
#mv temp.txt $VOCAB_FILE
#echo "Vocabulary size after filering:"
#wc -l $VOCAB_FILE
#echo ""

#echo "$ python $GET_FORMS_SCRIPT $POLIMORF_FILE_SCRIPT $VOCAB_FILE $BASE_FORMS_FILE $TAGSETS_FILE $CONNECT_FILE 2 2> not_found.txt"
#python $GET_FORMS_SCRIPT $POLIMORF_FILE $VOCAB_FILE temp.txt $TAGSETS_FILE $CONNECT_FILE 2 2> not_found.txt
#echo ""
# some base forms might have space and it's problem when reading string. without this replacement it would be necessare to check it in glove.c
#tr ' ' '_' < temp.txt > $BASE_FORMS_FILE
#rm temp.txt

#echo "$ $BUILDDIR/cooccur -memory $MEMORY -vocab-file $VOCAB_FILE -verbose $VERBOSE -window-size $WINDOW_SIZE < $CORPUS > $COOCCURRENCE_FILE"
#$BUILDDIR/cooccur -memory $MEMORY -vocab-file $VOCAB_FILE -verbose $VERBOSE -window-size $WINDOW_SIZE < $CORPUS > $COOCCURRENCE_FILE

#echo "$ $BUILDDIR/shuffle -memory $MEMORY -verbose $VERBOSE < $COOCCURRENCE_FILE > $COOCCURRENCE_SHUF_FILE"
#$BUILDDIR/shuffle -memory $MEMORY -verbose $VERBOSE < $COOCCURRENCE_FILE > $COOCCURRENCE_SHUF_FILE

#echo "$ $BUILDDIR/glove -save-file $SAVE_FILE -threads $NUM_THREADS -input-file $COOCCURRENCE_SHUF_FILE -x-max $X_MAX -iter $MAX_ITER -vector-size $VECTOR_SIZE -binary $BINARY -vocab-file $VOCAB_FILE -verbose $VERBOSE"
echo "$ $BUILDDIR/glove -save-file $SAVE_FILE -threads $NUM_THREADS -input-file $COOCCURRENCE_SHUF_FILE -x-max $X_MAX -iter $MAX_ITER -vector-size $VECTOR_SIZE -binary $BINARY -vocab-file $VOCAB_FILE -base-forms-file $BASE_FORMS_FILE -tagsets-file $TAGSETS_FILE -connect-file $CONNECT_FILE -verbose $VERBOSE -debug 1 -checkpoint-every $CHECKPOINT_EVERY"
$BUILDDIR/glove -save-file $SAVE_FILE -threads $NUM_THREADS -input-file $COOCCURRENCE_SHUF_FILE -x-max $X_MAX -iter $MAX_ITER -vector-size $VECTOR_SIZE -binary $BINARY -vocab-file $VOCAB_FILE -base-forms-file $BASE_FORMS_FILE -tagsets-file $TAGSETS_FILE -connect-file $CONNECT_FILE -verbose $VERBOSE -debug 1


if [ "$CORPUS" = 'text8' ]; then
   if [ "$1" = 'matlab' ]; then
       matlab -nodisplay -nodesktop -nojvm -nosplash < ./eval/matlab/read_and_evaluate.m 1>&2 
   elif [ "$1" = 'octave' ]; then
       octave < ./eval/octave/read_and_evaluate_octave.m 1>&2
   else
       echo "$ python eval/python/evaluate.py"
       python eval/python/evaluate.py
   fi
fi
