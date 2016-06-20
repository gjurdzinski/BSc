#!/bin/bash
set -x

python sum_vectors.py ~/Desktop/vectors/vectors_50/vectors.txt ~/Desktop/vectors/vectors_50/vectors_bf.txt ~/Desktop/vectors/vectors_50/vectors_ts.txt ~/Desktop/vectors/vectors_50/vectors_weighted_4_2_4 0.4 0.2 0.4
python sum_vectors.py ~/Desktop/vectors/vectors_50/vectors.txt ~/Desktop/vectors/vectors_50/vectors_bf.txt ~/Desktop/vectors/vectors_50/vectors_ts.txt ~/Desktop/vectors/vectors_50/vectors_weighted_4_3_3 0.4 0.3 0.3
python sum_vectors.py ~/Desktop/vectors/vectors_50/vectors.txt ~/Desktop/vectors/vectors_50/vectors_bf.txt ~/Desktop/vectors/vectors_50/vectors_ts.txt ~/Desktop/vectors/vectors_50/vectors_weighted_3_3_4 0.3 0.3 0.4
python sum_vectors.py ~/Desktop/vectors/vectors_50/vectors.txt ~/Desktop/vectors/vectors_50/vectors_bf.txt ~/Desktop/vectors/vectors_50/vectors_ts.txt ~/Desktop/vectors/vectors_50/vectors_weighted_5_2_3 0.5 0.2 0.3
python sum_vectors.py ~/Desktop/vectors/vectors_50/vectors.txt ~/Desktop/vectors/vectors_50/vectors_bf.txt ~/Desktop/vectors/vectors_50/vectors_ts.txt ~/Desktop/vectors/vectors_50/vectors_weighted_5_3_2 0.5 0.3 0.2

python sum_vectors.py ~/Desktop/vectors/vectors_100/vectors.txt ~/Desktop/vectors/vectors_100/vectors_bf.txt ~/Desktop/vectors/vectors_100/vectors_ts.txt ~/Desktop/vectors/vectors_100/vectors_weighted_4_2_4 0.4 0.2 0.4
python sum_vectors.py ~/Desktop/vectors/vectors_100/vectors.txt ~/Desktop/vectors/vectors_100/vectors_bf.txt ~/Desktop/vectors/vectors_100/vectors_ts.txt ~/Desktop/vectors/vectors_100/vectors_weighted_4_3_3 0.4 0.3 0.3
python sum_vectors.py ~/Desktop/vectors/vectors_100/vectors.txt ~/Desktop/vectors/vectors_100/vectors_bf.txt ~/Desktop/vectors/vectors_100/vectors_ts.txt ~/Desktop/vectors/vectors_100/vectors_weighted_3_3_4 0.3 0.3 0.4
python sum_vectors.py ~/Desktop/vectors/vectors_100/vectors.txt ~/Desktop/vectors/vectors_100/vectors_bf.txt ~/Desktop/vectors/vectors_100/vectors_ts.txt ~/Desktop/vectors/vectors_100/vectors_weighted_5_2_3 0.5 0.2 0.3
python sum_vectors.py ~/Desktop/vectors/vectors_100/vectors.txt ~/Desktop/vectors/vectors_100/vectors_bf.txt ~/Desktop/vectors/vectors_100/vectors_ts.txt ~/Desktop/vectors/vectors_100/vectors_weighted_5_3_2 0.5 0.3 0.2

./evaluate_wordnet.py
