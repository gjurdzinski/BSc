#!/bin/bash
set -x

#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_weighted_4_2_4 0.4 0.2 0.4
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_weighted_4_3_3 0.4 0.3 0.3
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_weighted_3_3_4 0.3 0.3 0.4
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_weighted_5_2_3 0.5 0.2 0.3
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_weighted_5_3_2 0.5 0.3 0.2
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_50/vectors_weighted_bf 1.0 0.0 0.0

#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_weighted_4_2_4 0.4 0.2 0.4
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_weighted_4_3_3 0.4 0.3 0.3
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_weighted_3_3_4 0.3 0.3 0.4
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_weighted_5_2_3 0.5 0.2 0.3
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_weighted_5_3_2 0.5 0.3 0.2
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_100/vectors_weighted_bf 1.0 0.0 0.0

#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_weighted_4_2_4 0.4 0.2 0.4
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_weighted_4_3_3 0.4 0.3 0.3
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_weighted_3_3_4 0.3 0.3 0.4
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_weighted_5_2_3 0.5 0.2 0.3
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_weighted_5_3_2 0.5 0.3 0.2
#python sum_vectors.py /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_bf.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_ts.txt /pio/scratch/1/i265983/BSc/GloVe/vectors_200/vectors_weighted_bf 1.0 0.0 0.0


python evaluate_wordnet.py
