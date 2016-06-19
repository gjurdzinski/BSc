#!/bin/bash

EVAL=eval/python/evaluate.py
VOCAB=corpus_and_stuff/vocab.txt

echo "------------------------------ VECTORS 50 OLD ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors.txt

echo "------------------------------ VECTORS 50 SUMALL ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_sumall.txt

echo "------------------------------ VECTORS 50 BF + TS ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_words.txt


python ../scripts/sum_vectors.py vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.6 0.4 0.0
echo "------------------------------ VECTORS 50 WEIGHTED BF(0.6) + TS(0.4) ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_weighted.txt

python ../scripts/sum_vectors.py vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.7 0.3 0.0
echo "------------------------------ VECTORS 50 WEIGHTED BF(0.7) + TS(0.3) ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_weighted.txt

python ../scripts/sum_vectors.py vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.8 0.2 0.0
echo "------------------------------ VECTORS 50 WEIGHTED BF(0.8) + TS(0.2) ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_weighted.txt

python ../scripts/sum_vectors.py vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.4 0.3 0.3
echo "------------------------------ VECTORS 50 WEIGHTED BF(0.4) + TS(0.3) + OLD(0.3) ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_weighted.txt

python ../scripts/sum_vectors.py vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.3 0.3 0.4
echo "------------------------------ VECTORS 50 WEIGHTED BF(0.3) + TS(0.3) + OLD(0.4) ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_weighted.txt

python ../scripts/sum_vectors.py vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.4 0.2 0.4
echo "------------------------------ VECTORS 50 WEIGHTED BF(0.4) + TS(0.2) + OLD(0.4) ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_weighted.txt

python ../scripts/sum_vectors.py vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.4 0.4 0.2
echo "------------------------------ VECTORS 50 WEIGHTED BF(0.4) + TS(0.4) + OLD(0.2) ------------------------------"
python $EVAL --vocab_file $VOCAB --vectors_file vectors_50/vectors_weighted.txt

