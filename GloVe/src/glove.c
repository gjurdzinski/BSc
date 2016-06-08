//  GloVe: Global Vectors for Word Representation
//
//  Copyright (c) 2014 The Board of Trustees of
//  The Leland Stanford Junior University. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//
//
//  For more information, bug reports, fixes, contact:
//    Jeffrey Pennington (jpennin@stanford.edu)
//    GlobalVectors@googlegroups.com
//    http://nlp.stanford.edu/projects/glove/


#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

#define _FILE_OFFSET_BITS 64
#define MAX_STRING_LENGTH 1000

#define GJu 1

typedef double real;

typedef struct cooccur_rec {
    int word1;
    int word2;
    real val;
} CREC;

int verbose = 2; // 0, 1, or 2
int use_unk_vec = 0; // 0 or 1, 1 in original GloVe
int num_threads = 8; // pthreads
int num_iter = 25; // Number of full passes through cooccurrence matrix
int vector_size = 50; // Word vector size
int save_gradsq = 0; // By default don't save squared gradient values
int use_binary = 0; // 0: save as text files; 1: save as binary; 2: both. For binary, save both word and context word vectors.
int model = 2; // For text file output only. 0: concatenate word and context vectors (and biases) i.e. save everything; 1: Just save word vectors (no bias); 2: Save (word + context word) vectors (no biases)
int checkpoint_every = 0; // checkpoint the model for every checkpoint_every iterations. Do nothing if checkpoint_every <= 0
real eta = 0.05; // Initial learning rate
real alpha = 0.75, x_max = 100.0; // Weighting function parameters, not extremely sensitive to corpus, though may need adjustment for very small or very large corpora
real *W, *gradsq, *cost;
long long num_lines, *lines_per_thread, vocab_size;
char *vocab_file, *input_file, *save_W_file, *save_gradsq_file;
#if GJu
real *W_bf, *W_ts; // W_tagsets and W_base_forms
real *gradsq_bf, *gradsq_ts, *cost2;
char *save_W_bf_file, *save_W_ts_file;
char *connect_file, *base_forms_file, *tagsets_file;
long long base_forms_size, tagsets_size;
char *save_gradsq_bf_file, *save_gradsq_ts_file;
long long *word_bf_ts; // 2D array, each entry consist of { base form number, tagset number }, like in connect file
#endif
int DEBUG = 0;


/* Efficient string comparison */
int scmp( char *s1, char *s2 ) {
    while (*s1 != '\0' && *s1 == *s2) {s1++; s2++;}
    return(*s1 - *s2);
}

void initialize_parameters() {
    long long a, b;
    vector_size++; // Temporarily increment to allocate space for bias

    /* Allocate space for word vectors and context word vectors, and correspodning gradsq */
    a = posix_memalign((void **)&W, 128, 2 * vocab_size * (vector_size + 1) * sizeof(real)); // Might perform better than malloc
    if (W == NULL) {
        fprintf(stderr, "Error allocating memory for W\n");
        exit(1);
    }
    a = posix_memalign((void **)&gradsq, 128, 2 * vocab_size * (vector_size + 1) * sizeof(real)); // Might perform better than malloc
    if (gradsq == NULL) {
        fprintf(stderr, "Error allocating memory for gradsq\n");
        exit(1);
    }
    for (b = 0; b < vector_size; b++) for (a = 0; a < 2 * vocab_size; a++) W[a * vector_size + b] = (rand() / (real)RAND_MAX - 0.5) / vector_size;
    for (b = 0; b < vector_size; b++) for (a = 0; a < 2 * vocab_size; a++) gradsq[a * vector_size + b] = 1.0; // So initial value of eta is equal to initial learning rate

    #if GJu
    a = posix_memalign((void **)&W_bf, 128, 2 * base_forms_size * (vector_size + 1) * sizeof(real)); // Might perform better than malloc
    if (W_bf == NULL) {
        fprintf(stderr, "Error allocating memory for W_bf\n");
        exit(1);
    }
    a = posix_memalign((void **)&W_ts, 128, 2 * tagsets_size * (vector_size + 1) * sizeof(real)); // Might perform better than malloc
    if (W_ts == NULL) {
        fprintf(stderr, "Error allocating memory for W_ts\n");
        exit(1);
    }
    for (b = 0; b < vector_size; b++) for (a = 0; a < 2 * base_forms_size; a++) W_bf[a * vector_size + b] = (rand() / (real)RAND_MAX - 0.5) / vector_size;
    for (b = 0; b < vector_size; b++) for (a = 0; a < 2 * tagsets_size;    a++) W_ts[a * vector_size + b] = (rand() / (real)RAND_MAX - 0.5) / vector_size;

    a = posix_memalign((void **)&gradsq_bf, 128, 2 * base_forms_size * (vector_size + 1) * sizeof(real)); // Might perform better than malloc
    if (gradsq_bf == NULL) {
        fprintf(stderr, "Error allocating memory for gradsq_bf\n");
        exit(1);
    }
    a = posix_memalign((void **)&gradsq_ts, 128, 2 * tagsets_size * (vector_size + 1) * sizeof(real)); // Might perform better than malloc
    if (gradsq_ts == NULL) {
        fprintf(stderr, "Error allocating memory for gradsq_ts\n");
        exit(1);
    }
    for (b = 0; b < vector_size; b++) for (a = 0; a < 2 * base_forms_size; a++) gradsq_bf[a * vector_size + b] = 1.0; // So initial value of eta is equal to initial learning rate
    for (b = 0; b < vector_size; b++) for (a = 0; a < 2 * tagsets_size;    a++) gradsq_ts[a * vector_size + b] = 1.0; // So initial value of eta is equal to initial learning rate
    #endif

    vector_size--;
}

inline real check_nan(real update) {
    if (isnan(update) || isinf(update)) {
        fprintf(stderr,"\ncaught NaN in update");
        return 0.;
    } else {
        return update;
    }
}

// int licznik = 0;
/* Train the GloVe model */
void *glove_thread(void *vid) {
    long long a, b ,l1, l2;
    long long id = *(long long*)vid;
    CREC cr;
    real diff, fdiff, temp1, temp2;
    FILE *fin;
    fin = fopen(input_file, "rb");
    fseeko(fin, (num_lines / num_threads * id) * (sizeof(CREC)), SEEK_SET); //Threads spaced roughly equally throughout file
    cost[id] = 0;

    real* W_updates1 = (real*)malloc(vector_size * sizeof(real));
    real* W_updates2 = (real*)malloc(vector_size * sizeof(real));

    #if GJu
    if (DEBUG > 1) fprintf(stderr, "Glove thread %lld\n", id);

    long long bf1, bf2, ts1, ts2;
    real diff2, fdiff2;
    cost2[id] = 0;

    real *W_bf_updates1 = (real*)malloc(vector_size * sizeof(real)),
         *W_ts_updates1 = (real*)malloc(vector_size * sizeof(real));
    real *W_bf_updates2 = (real*)malloc(vector_size * sizeof(real)),
         *W_ts_updates2 = (real*)malloc(vector_size * sizeof(real));
    #endif

    for (a = 0; a < lines_per_thread[id]; a++) {
        fread(&cr, sizeof(CREC), 1, fin);
        if (feof(fin)) break;
        if (cr.word1 < 1 || cr.word2 < 1) { continue; }
        
        /* Get location of words in W & gradsq */
        l1 = (cr.word1 - 1LL) * (vector_size + 1); // cr word indices start at 1
        l2 = ((cr.word2 - 1LL) + vocab_size) * (vector_size + 1); // shift by vocab_size to get separate vectors for context words
        if (DEBUG > 3) fprintf(stderr, "On words %d and %d\n", cr.word1, cr.word2);

        /* Calculate cost, save diff for gradients */
        // cost function (from paper):
        // J = sum_{i,j=1}^V f(X_{ij}) * (w_i^T * w'_j + b_i + b'_j - log(X_{ij}))^2
        // f(x) = x < x_max ? (x / x_max) ^ alpha : 1
        diff = 0;
        for (b = 0; b < vector_size; b++) diff += W[b + l1] * W[b + l2]; // dot product of word and context word vector
        diff += W[vector_size + l1] + W[vector_size + l2] - log(cr.val); // add separate bias for each word
        fdiff = (cr.val > x_max) ? diff : pow(cr.val / x_max, alpha) * diff; // multiply weighting function (f) with diff

        // Check for NaN and inf() in the diffs.
        if (isnan(diff) || isnan(fdiff) || isinf(diff) || isinf(fdiff)) {
            fprintf(stderr,"\n\nCaught NaN in diff for kdiff for thread. Skipping update\n");
			#if GJu
			fprintf(stderr,"NaN on words %d and %d, l1 = %lld, l2 = %lld, b1 = %lld, ts1 = %lld, bf2 = %lld, ts2 = %lld\n",
				cr.word1, cr.word2, l1, l2,
				(word_bf_ts[2 * (cr.word1 - 1LL) + 0]					- 1LL) * (vector_size + 1),
		        (word_bf_ts[2 * (cr.word1 - 1LL) + 1] 					- 1LL) * (vector_size + 1),
        		(word_bf_ts[2 * (cr.word2 - 1LL) + 0] + base_forms_size - 1LL) * (vector_size + 1),
        		(word_bf_ts[2 * (cr.word2 - 1LL) + 1] +    tagsets_size - 1LL) * (vector_size + 1));
			fprintf(stderr,"W size is %lld, W_bf size if %lld, W_ts size is %lld\n",
				2 * vocab_size		* (vector_size + 2),
				2 * base_forms_size * (vector_size + 2),
				2 * tagsets_size	* (vector_size + 2));
			for (b = 0; b < vector_size; b++)
				fprintf(stderr, "W[%lld + %lld] = %lf, W[%lld + %lld] = %lf\n", b, l1, W[b + l1], b, l2, W[b + l2]);
			fprintf(stderr, "W[vector_size + l1] = %lf, W[vector_size + l2] = %lf, log(%lf) = %lf", W[vector_size + l1], W[vector_size + l2], cr.val, log(cr.val));
			#endif
            continue;
        }

        cost[id] += 0.5 * fdiff * diff; // weighted squared error

        /* Adaptive gradient updates */
        // <GJ> as far as I understand eta is learning rate
        fdiff *= eta; // for ease in calculating gradient
        real W_updates1_sum = 0;
        real W_updates2_sum = 0;

        #if GJu
        // -1 is because entries in word_bf_ts start with 1
        bf1 = (word_bf_ts[2 * (cr.word1 - 1LL) + 0]					  - 1LL) * (vector_size + 1);
        ts1 = (word_bf_ts[2 * (cr.word1 - 1LL) + 1]                   - 1LL) * (vector_size + 1);
        bf2 = (word_bf_ts[2 * (cr.word2 - 1LL) + 0] + base_forms_size - 1LL) * (vector_size + 1);
        ts2 = (word_bf_ts[2 * (cr.word2 - 1LL) + 1] +    tagsets_size - 1LL) * (vector_size + 1);

        if (DEBUG > 3) fprintf(stderr, "bf1 = %lld, ts1 = %lld, bf2 = %lld, ts2 = %lld\n", bf1, ts1, bf2, ts2);

        diff2 = 0;
        for (b = 0; b < vector_size; b++) diff2 += (W_bf[b + bf1] + W_ts[b + ts1]) * (W_bf[b + bf2] + W_ts[b + ts2]);
        diff2 += W_bf[vector_size + bf1] + W_ts[vector_size + ts1] +
                 W_bf[vector_size + bf2] + W_ts[vector_size + ts2] - log(cr.val); // add separate bias for each word
        fdiff2 = (cr.val > x_max) ? diff2 : pow(cr.val / x_max, alpha) * diff2; // multiply weighting function (f) with diff

        if (isnan(diff2) || isnan(fdiff2) || isinf(diff2) || isinf(fdiff2)) {
            fprintf(stderr,"\n\nCaught NaN in diff2 for kdiff2 for thread. Skipping update\n");
			fprintf(stderr,"NaN on words %8d and %8d, l1 = %8lld, l2 = %8lld, b1 = %8lld, ts1 = %8lld, bf2 = %8lld, ts2 = %8lld\n",
				cr.word1, cr.word2, l1, l2,
				(word_bf_ts[2 * (cr.word1 - 1LL) + 0]					- 1LL) * (vector_size + 1),
		        (word_bf_ts[2 * (cr.word1 - 1LL) + 1] 					- 1LL) * (vector_size + 1),
        		(word_bf_ts[2 * (cr.word2 - 1LL) + 0] + base_forms_size - 1LL) * (vector_size + 1),
        		(word_bf_ts[2 * (cr.word2 - 1LL) + 1] +    tagsets_size - 1LL) * (vector_size + 1));
			fprintf(stderr,"W size is %9lld, W_bf size if %9lld, W_ts size is %9lld\n",
				2 * vocab_size		* (vector_size + 2),
				2 * base_forms_size * (vector_size + 2),
				2 * tagsets_size	* (vector_size + 2));
			for (b = 0; b < vector_size; b++) {
				fprintf(stderr, "W_bf[%lld + %lld] = %lf, W_ts[%lld + %lld] = %lf\n", b, bf1, W_bf[b + bf1], b, ts1, W_ts[b + ts1]);
				fprintf(stderr, "W_bf[%lld + %lld] = %lf, W_ts[%lld + %lld] = %lf\n", b, bf2, W_bf[b + bf2], b, ts2, W_ts[b + ts2]);
			}
            continue;
        }

        // diff is just (<fomula from paper that should be squared>),
        // without ^2, that's why we have fdiff * diff
        // (I don't exactly know what 0.5 is for)
        // if (0.5 * fdiff2 * diff2 > 300) {
        //     fprintf(stderr, " cost[id] raised by %lf (0.5 * %lf * %lf)\n", 0.5 * fdiff * diff, fdiff, diff);
        //     fprintf(stderr, "cost2[id] raised by %lf (0.5 * %lf * %lf)\n", 0.5 * fdiff2 * diff2, fdiff2, diff2);
        //     for (b = 0; b < vector_size && licznik <= 4*vector_size; b++) {
        //         // diff2 += (W_bf[b + bf1] + W_ts[b + ts1]) * (W_bf[b + bf2] + W_ts[b + ts2]);
        //         fprintf(stderr, "\tW_bf[b + bf1] = %lf, W_ts[b + ts1] = %lf\n\tW_bf[b + bf2] = %lf, W_ts[b + ts2] = %lf\n", W_bf[b + bf1], W_ts[b + ts1], W_bf[b + bf2], W_ts[b + ts2]);
        //         licznik++;
        //     }
        //     if (licznik >= vector_size)
        //         exit(1);
        // }
        cost2[id] += 0.5 * fdiff2 * diff2;

        fdiff2 *= eta;
        real W_bf_updates1_sum = 0, W_ts_updates1_sum = 0;
        real W_bf_updates2_sum = 0, W_ts_updates2_sum = 0;

        real temp_bf1, temp_bf2, temp_ts1, temp_ts2;
        #endif

        for (b = 0; b < vector_size; b++) {
            // learning rate times gradient for word vectors
            temp1 = fdiff * W[b + l2];
            temp2 = fdiff * W[b + l1];

            // adaptive updates
            W_updates1[b] = temp1 / sqrt(gradsq[b + l1]);
            W_updates2[b] = temp2 / sqrt(gradsq[b + l2]);
            W_updates1_sum += W_updates1[b];
            W_updates2_sum += W_updates2[b];
            gradsq[b + l1] += temp1 * temp1;
            gradsq[b + l2] += temp2 * temp2;

            #if GJu
			// CZY JA TU ZLE GRADIENT LICZE?!
            temp_bf1 = fdiff2 * (W_bf[b + bf2] + W_ts[b + ts2]);
            temp_ts1 = fdiff2 * (W_bf[b + bf2] + W_ts[b + ts2]);
            temp_bf2 = fdiff2 * (W_bf[b + bf1] + W_ts[b + ts1]);
            temp_ts2 = fdiff2 * (W_bf[b + bf1] + W_ts[b + ts1]);

            W_bf_updates1[b] = temp_bf1 / sqrt(gradsq_bf[b + bf1]);
            W_ts_updates1[b] = temp_ts1 / sqrt(gradsq_ts[b + ts1]);
            W_bf_updates2[b] = temp_bf2 / sqrt(gradsq_bf[b + bf2]);
            W_ts_updates2[b] = temp_ts2 / sqrt(gradsq_ts[b + ts2]);
            W_bf_updates1_sum += W_bf_updates1[b];
            W_ts_updates1_sum += W_ts_updates1[b];
            W_bf_updates2_sum += W_bf_updates2[b];
            W_ts_updates2_sum += W_ts_updates2[b];
            gradsq_bf[b + bf1] += temp_bf1 * temp_bf1;
            gradsq_ts[b + ts1] += temp_ts1 * temp_ts1;
            gradsq_bf[b + bf2] += temp_bf2 * temp_bf2;
            gradsq_ts[b + ts2] += temp_ts2 * temp_ts2;
            #endif
        }
        if (!isnan(W_updates1_sum) && !isinf(W_updates1_sum) && !isnan(W_updates2_sum) && !isinf(W_updates2_sum)) {
            for (b = 0; b < vector_size; b++) {
                W[b + l1] -= W_updates1[b];
                W[b + l2] -= W_updates2[b];
            }
        }

        // updates for bias terms
        W[vector_size + l1] -= check_nan(fdiff / sqrt(gradsq[vector_size + l1]));
        W[vector_size + l2] -= check_nan(fdiff / sqrt(gradsq[vector_size + l2]));
        fdiff *= fdiff;
        gradsq[vector_size + l1] += fdiff;
        gradsq[vector_size + l2] += fdiff;
        
        #if GJu
        if (!isnan(W_bf_updates1_sum) && !isinf(W_bf_updates1_sum) && !isnan(W_ts_updates1_sum) && !isinf(W_ts_updates1_sum) &&
            !isnan(W_bf_updates2_sum) && !isinf(W_bf_updates2_sum) && !isnan(W_ts_updates2_sum) && !isinf(W_ts_updates2_sum)) {
            for (b = 0; b < vector_size; b++) {
                W_bf[b + bf1] -= W_bf_updates1[b];
                W_ts[b + ts1] -= W_ts_updates1[b];
                W_bf[b + bf2] -= W_bf_updates2[b];
                W_ts[b + ts2] -= W_ts_updates2[b];
            }
        }

        W_bf[vector_size + bf1] -= check_nan(fdiff2 / sqrt(gradsq_bf[vector_size + bf1]));
        W_ts[vector_size + ts1] -= check_nan(fdiff2 / sqrt(gradsq_ts[vector_size + ts1]));
        W_bf[vector_size + bf2] -= check_nan(fdiff2 / sqrt(gradsq_bf[vector_size + bf2]));
        W_ts[vector_size + ts2] -= check_nan(fdiff2 / sqrt(gradsq_ts[vector_size + ts2]));
        fdiff2 *= fdiff2;
        gradsq_bf[vector_size + bf1] += fdiff2;
        gradsq_ts[vector_size + ts1] += fdiff2;
        gradsq_bf[vector_size + bf2] += fdiff2;
        gradsq_ts[vector_size + ts2] += fdiff2;
        #endif
    }
    free(W_updates1);
    free(W_updates2);
    #if GJu
    free(W_bf_updates1);
    free(W_ts_updates1);
    free(W_bf_updates2);
    free(W_ts_updates2);
    #endif
    
    fclose(fin);
    pthread_exit(NULL);
}

/* Save params to file */
int save_params(int nb_iter) {
    /*
     * nb_iter is the number of iteration (= a full pass through the cooccurrence matrix).
     *   nb_iter > 0 => checkpointing the intermediate parameters, so nb_iter is in the filename of output file.
     *   else        => saving the final paramters, so nb_iter is ignored.
     */
	fprintf(stderr, "saving params\n");
    long long a, b;
    char format[20];
    char output_file[MAX_STRING_LENGTH], output_file_gsq[MAX_STRING_LENGTH];
    char *word = malloc(sizeof(char) * MAX_STRING_LENGTH + 1);
    FILE *fid, *fout, *fgs;

    #if GJu
    char output_file_bf[MAX_STRING_LENGTH], output_file_ts[MAX_STRING_LENGTH],
        output_file_gsq_bf[MAX_STRING_LENGTH], output_file_gsq_ts[MAX_STRING_LENGTH];
    FILE *fout_bf, *fout_ts, *fgs_bf, *fgs_ts, *fid_bf, *fid_ts;
    char output_file2[MAX_STRING_LENGTH];
    FILE *fout2;
    #endif
    
    if (use_binary > 0) { // Save parameters in binary file
        if (nb_iter <= 0)
            sprintf(output_file,"%s.bin",save_W_file);
        else
            sprintf(output_file,"%s.%03d.bin",save_W_file,nb_iter);

        fout = fopen(output_file,"wb");
        if (fout == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_W_file); return 1;}
        for (a = 0; a < 2 * (long long)vocab_size * (vector_size + 1); a++) fwrite(&W[a], sizeof(real), 1,fout);
        fclose(fout);
        if (save_gradsq > 0) {
            if (nb_iter <= 0)
                sprintf(output_file_gsq,"%s.bin",save_gradsq_file);
            else
                sprintf(output_file_gsq,"%s.%03d.bin",save_gradsq_file,nb_iter);

            fgs = fopen(output_file_gsq,"wb");
            if (fgs == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_gradsq_file); return 1;}
            for (a = 0; a < 2 * (long long)vocab_size * (vector_size + 1); a++) fwrite(&gradsq[a], sizeof(real), 1,fgs);
            fclose(fgs);
        }

        #if GJu
        if (nb_iter <= 0) {
            sprintf(output_file_bf,"%s.bin",save_W_bf_file);
            sprintf(output_file_ts,"%s.bin",save_W_ts_file);
        }
        else {
            sprintf(output_file_bf,"%s.%03d.bin",save_W_bf_file,nb_iter);
            sprintf(output_file_ts,"%s.%03d.bin",save_W_ts_file,nb_iter);
        }

        fout_bf = fopen(output_file_bf,"wb");
        fout_ts = fopen(output_file_ts,"wb");
        if (fout_bf == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_W_bf_file); return 1;}
        if (fout_ts == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_W_ts_file); return 1;}
        for (a = 0; a < 2 * (long long)base_forms_size * (vector_size + 1); a++)
            fwrite(&W_bf[a], sizeof(real), 1,fout_bf);
        for (a = 0; a < 2 * (long long)tagsets_size * (vector_size + 1); a++)
            fwrite(&W_ts[a], sizeof(real), 1,fout_ts);
        fclose(fout_bf);
        fclose(fout_ts);
        if (save_gradsq > 0) {
            if (nb_iter <= 0) {
                sprintf(output_file_gsq_bf,"%s.bin",save_gradsq_bf_file);
                sprintf(output_file_gsq_ts,"%s.bin",save_gradsq_ts_file);
            }
            else {
                sprintf(output_file_gsq_bf,"%s.%03d.bin",save_gradsq_bf_file,nb_iter);
                sprintf(output_file_gsq_ts,"%s.%03d.bin",save_gradsq_ts_file,nb_iter);
            }

            fgs_bf = fopen(output_file_gsq_bf,"wb");
            fgs_ts = fopen(output_file_gsq_ts,"wb");
            if (fgs_bf == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_gradsq_bf_file); return 1;}
            if (fgs_ts == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_gradsq_ts_file); return 1;}
            for (a = 0; a < 2 * (long long)base_forms_size * (vector_size + 1); a++)
                fwrite(&gradsq_bf[a], sizeof(real), 1,fgs_bf);
            for (a = 0; a < 2 * (long long)tagsets_size * (vector_size + 1); a++)
                fwrite(&gradsq_ts[a], sizeof(real), 1,fgs_ts);
            fclose(fgs_bf);
            fclose(fgs_ts);
        }
        #endif
    }
    if (use_binary != 1) { // Save parameters in text file
        if (nb_iter <= 0)
            sprintf(output_file,"%s.txt",save_W_file);
        else
            sprintf(output_file,"%s.%03d.txt",save_W_file,nb_iter);
        if (save_gradsq > 0) {
            if (nb_iter <= 0)
                sprintf(output_file_gsq,"%s.txt",save_gradsq_file);
            else
                sprintf(output_file_gsq,"%s.%03d.txt",save_gradsq_file,nb_iter);

            fgs = fopen(output_file_gsq,"wb");
            if (fgs == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_gradsq_file); return 1;}
        }
        fout = fopen(output_file,"wb");
        if (fout == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_W_file); return 1;}
        fid = fopen(vocab_file, "r");
        sprintf(format,"%%%ds",MAX_STRING_LENGTH);
        if (fid == NULL) {fprintf(stderr, "Unable to open file %s.\n",vocab_file); return 1;}
        for (a = 0; a < vocab_size; a++) {
            if (fscanf(fid,format,word) == 0) return 1;
            // input vocab cannot contain special <unk> keyword
            if (strcmp(word, "<unk>") == 0) return 1;
            fprintf(fout, "%s",word);
            if (model == 0) { // Save all parameters (including bias)
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout," %lf", W[a * (vector_size + 1) + b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout," %lf", W[(vocab_size + a) * (vector_size + 1) + b]);
            }
            if (model == 1) // Save only "word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout," %lf", W[a * (vector_size + 1) + b]);
            if (model == 2) // Save "word + context word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout," %lf", W[a * (vector_size + 1) + b] + W[(vocab_size + a) * (vector_size + 1) + b]);
            fprintf(fout,"\n");
            if (save_gradsq > 0) { // Save gradsq
                fprintf(fgs, "%s",word);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fgs," %lf", gradsq[a * (vector_size + 1) + b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fgs," %lf", gradsq[(vocab_size + a) * (vector_size + 1) + b]);
                fprintf(fgs,"\n");
            }
            if (fscanf(fid,format,word) == 0) return 1; // Eat irrelevant frequency entry
        }

        if (use_unk_vec) {
            real* unk_vec = (real*)calloc((vector_size + 1), sizeof(real));
            real* unk_context = (real*)calloc((vector_size + 1), sizeof(real));
            word = "<unk>";

            int num_rare_words = vocab_size < 100 ? vocab_size : 100;

            for (a = vocab_size - num_rare_words; a < vocab_size; a++) {
                for (b = 0; b < (vector_size + 1); b++) {
                    unk_vec[b] += W[a * (vector_size + 1) + b] / num_rare_words;
                    unk_context[b] += W[(vocab_size + a) * (vector_size + 1) + b] / num_rare_words;
                }
            }

            fprintf(fout, "%s",word);
            if (model == 0) { // Save all parameters (including bias)
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout," %lf", unk_vec[b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout," %lf", unk_context[b]);
            }
            if (model == 1) // Save only "word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout," %lf", unk_vec[b]);
            if (model == 2) // Save "word + context word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout," %lf", unk_vec[b] + unk_context[b]);
            fprintf(fout,"\n");

            free(unk_vec);
            free(unk_context);
        }

        fclose(fid);
        fclose(fout);
        if (save_gradsq > 0) fclose(fgs);


        #if GJu
        if (nb_iter <= 0) {
            sprintf(output_file_bf,"%s.txt",save_W_bf_file);
            sprintf(output_file_ts,"%s.txt",save_W_ts_file);
        }
        else {
            sprintf(output_file_bf,"%s.%03d.txt",save_W_bf_file,nb_iter);
            sprintf(output_file_ts,"%s.%03d.txt",save_W_ts_file,nb_iter);
        }
        if (save_gradsq > 0) {
            if (nb_iter <= 0) {
                sprintf(output_file_gsq_bf,"%s.txt",save_gradsq_bf_file);
                sprintf(output_file_gsq_ts,"%s.txt",save_gradsq_ts_file);
            }
            else {
                sprintf(output_file_gsq_bf,"%s.%03d.txt",save_gradsq_bf_file,nb_iter);
                sprintf(output_file_gsq_ts,"%s.%03d.txt",save_gradsq_ts_file,nb_iter);
            }

            fgs_bf = fopen(output_file_gsq_bf,"wb");
            if (fgs_bf == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_gradsq_bf_file); return 1;}
            fgs_ts = fopen(output_file_gsq_ts,"wb");
            if (fgs_ts == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_gradsq_ts_file); return 1;}
        }
        fout_bf = fopen(output_file_bf,"wb");
        if (fout_bf == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_W_bf_file); return 1;}
        fid_bf = fopen(base_forms_file, "r");
        if (fid_bf == NULL) {fprintf(stderr, "Unable to open file %s.\n",base_forms_file); return 1;}
        sprintf(format,"%%%ds",MAX_STRING_LENGTH);
        for (a = 0; a < base_forms_size; a++) {
            if (fscanf(fid_bf,format,word) == 0) return 1;
            // input vocab cannot contain special <unk> keyword
            if (strcmp(word, "<unk>") == 0) return 1;
            fprintf(fout_bf, "%s",word);
            if (model == 0) { // Save all parameters (including bias)
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout_bf," %lf", W_bf[a * (vector_size + 1) + b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout_bf," %lf", W_bf[(base_forms_size + a) * (vector_size + 1) + b]);
            }
            if (model == 1) // Save only "word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout_bf," %lf", W_bf[a * (vector_size + 1) + b]);
            if (model == 2) // Save "word + context word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout_bf," %lf", W_bf[a * (vector_size + 1) + b] + W_bf[(base_forms_size + a) * (vector_size + 1) + b]);
            fprintf(fout_bf,"\n");
            if (save_gradsq > 0) { // Save gradsq
                fprintf(fgs_bf, "%s",word);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fgs_bf," %lf", gradsq_bf[a * (vector_size + 1) + b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fgs_bf," %lf", gradsq_bf[(base_forms_size + a) * (vector_size + 1) + b]);
                fprintf(fgs_bf,"\n");
            }
            //if (fscanf(fid_bf,format,word) == 0) return 1; // Eat irrelevant frequency entry
        }
        
        // we don't use <unk> so I didn't implement it

        fclose(fid_bf);
        fclose(fout_bf);
        if (save_gradsq > 0) fclose(fgs_bf);


        fout_ts = fopen(output_file_ts,"wb");
        if (fout_ts == NULL) {fprintf(stderr, "Unable to open file %s.\n",save_W_ts_file); return 1;}
        fid_ts = fopen(tagsets_file, "r");
        if (fid_ts == NULL) {fprintf(stderr, "Unable to open file %s.\n",tagsets_file); return 1;}
        for (a = 0; a < tagsets_size; a++) {
            if (fscanf(fid_ts,format,word) == 0) return 1;
            // input vocab cannot contain special <unk> keyword
            if (strcmp(word, "<unk>") == 0) return 1;
            fprintf(fout_ts, "%s",word);
            if (model == 0) { // Save all parameters (including bias)
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout_ts," %lf", W_ts[a * (vector_size + 1) + b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout_ts," %lf", W_ts[(tagsets_size + a) * (vector_size + 1) + b]);
            }
            if (model == 1) // Save only "word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout_ts," %lf", W_ts[a * (vector_size + 1) + b]);
            if (model == 2) // Save "word + context word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout_ts," %lf", W_ts[a * (vector_size + 1) + b] + W_ts[(tagsets_size + a) * (vector_size + 1) + b]);
            fprintf(fout_ts,"\n");
            if (save_gradsq > 0) { // Save gradsq
                fprintf(fgs_ts, "%s",word);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fgs_ts," %lf", gradsq_ts[a * (vector_size + 1) + b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fgs_ts," %lf", gradsq_ts[(tagsets_size + a) * (vector_size + 1) + b]);
                fprintf(fgs_ts,"\n");
            }
            //if (fscanf(fid_ts,format,word) == 0) return 1; // Eat irrelevant frequency entry
        }
        
        // we don't use <unk> so I didn't implement it

        fclose(fid_ts);
        fclose(fout_ts);
        if (save_gradsq > 0) fclose(fgs_ts);

        // saving word vectors (base form vector + tagset vector)
        if (nb_iter <= 0)
            sprintf(output_file2,"%s_2.txt",save_W_file);
        else
            sprintf(output_file2,"%s.%03d_2.txt",save_W_file,nb_iter);
        fout2 = fopen(output_file2,"wb");
        if (fout2 == NULL) {fprintf(stderr, "Unable to open file (2) %s.\n",save_W_file); return 1;}
        fid = fopen(vocab_file, "r");
        sprintf(format,"%%%ds",MAX_STRING_LENGTH);
        if (fid == NULL) {fprintf(stderr, "Unable to open file %s.\n",vocab_file); return 1;}
        for (a = 0; a < vocab_size; a++) {
            long long bf1 = word_bf_ts[2 * a + 0] * (vector_size + 1); // cr word indices start at 1, multiplied by 2 - each entry of word_bf_ts containt 2 long longs
            long long ts1 = word_bf_ts[2 * a + 1] * (vector_size + 1);
            long long bf2 = (word_bf_ts[2 * a + 0] + vocab_size) * (vector_size + 1); // shift by vocab_size to get separate vectors for context words
            long long ts2 = (word_bf_ts[2 * a + 1] + vocab_size) * (vector_size + 1);

            if (fscanf(fid,format,word) == 0) return 1;
            // input vocab cannot contain special <unk> keyword
            if (strcmp(word, "<unk>") == 0) return 1;
            fprintf(fout2, "%s",word);
            if (model == 0) { // Save all parameters (including bias)
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout2," %lf", W_bf[bf1 + b] + W_ts[ts1 + b]);
                for (b = 0; b < (vector_size + 1); b++) fprintf(fout2," %lf", W_bf[bf2 + b] + W_ts[ts2 + b]);
            }
            if (model == 1) // Save only "word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout2," %lf", W_bf[bf1 + b] + W_ts[ts1 + b]);
            if (model == 2) // Save "word + context word" vectors (without bias)
                for (b = 0; b < vector_size; b++) fprintf(fout2," %lf", W_bf[bf1 + b] + W_ts[ts1 + b] + W_bf[bf2 + b] + W_bf[ts2 + b]);
            fprintf(fout2,"\n");
            if (fscanf(fid,format,word) == 0) return 1; // Eat irrelevant frequency entry
        }
        fclose(fid);
        fclose(fout2);
        #endif
    }
	fprintf(stderr, "saving params ended\n");
    return 0;
}

/* Train model */
int train_glove() {
    long long a, file_size;
    int save_params_return_code;
    int b;
    FILE *fin;
    real total_cost = 0;
    #if GJu
    real total_cost2 = 0;
    #endif

    fprintf(stderr, "TRAINING MODEL\n");
    
    fin = fopen(input_file, "rb");
    if (fin == NULL) {fprintf(stderr,"Unable to open cooccurrence file %s.\n",input_file); return 1;}
    fseeko(fin, 0, SEEK_END);
    file_size = ftello(fin);
    num_lines = file_size/(sizeof(CREC)); // Assuming the file isn't corrupt and consists only of CREC's
    fclose(fin);
    fprintf(stderr,"Read %lld lines.\n", num_lines);
    if (verbose > 1) fprintf(stderr,"Initializing parameters...");
    initialize_parameters();
    if (verbose > 1) fprintf(stderr,"done.\n");
    if (verbose > 0) fprintf(stderr,"vector size: %d\n", vector_size);
    if (verbose > 0) fprintf(stderr,"vocab size: %lld\n", vocab_size);
    if (verbose > 0) fprintf(stderr,"x_max: %lf\n", x_max);
    if (verbose > 0) fprintf(stderr,"alpha: %lf\n", alpha);

	#if GJu
    if (DEBUG > 1) {
        int ii, ii2;
        fprintf(stderr, "base form vectors examples:\n");
        for (ii = 0; ii < 5; ii++) {
            for (ii2 = 0; ii2 < vector_size + 1; ii2++)
                fprintf(stderr, "%lf ", W_bf[ii * (vector_size + 1) + ii2]);
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "tagset vectors examples:\n");
        for (ii = 0; ii < 5; ii++) {
            for (ii2 = 0; ii2 < vector_size + 1; ii2++)
                fprintf(stderr, "%lf ", W_ts[ii * (vector_size + 1) + ii2]);
            fprintf(stderr, "\n");
        }
    }
	#endif

    pthread_t *pt = (pthread_t *)malloc(num_threads * sizeof(pthread_t));
    lines_per_thread = (long long *) malloc(num_threads * sizeof(long long));
    
    time_t rawtime;
    struct tm *info;
    char time_buffer[80];
    // Lock-free asynchronous SGD
    for (b = 0; b < num_iter; b++) {
        total_cost = 0;
        for (a = 0; a < num_threads - 1; a++) lines_per_thread[a] = num_lines / num_threads;
        lines_per_thread[a] = num_lines / num_threads + num_lines % num_threads;
        long long *thread_ids = (long long*)malloc(sizeof(long long) * num_threads);
        for (a = 0; a < num_threads; a++) thread_ids[a] = a;
        for (a = 0; a < num_threads; a++) pthread_create(&pt[a], NULL, glove_thread, (void *)&thread_ids[a]);
        for (a = 0; a < num_threads; a++) pthread_join(pt[a], NULL);
        for (a = 0; a < num_threads; a++) total_cost += cost[a];
        #if GJu
        total_cost2 = 0;
        for (a = 0; a < num_threads; a++) total_cost2 += cost2[a];
        #endif
        free(thread_ids);

        time(&rawtime);
        info = localtime(&rawtime);
        strftime(time_buffer,80,"%x - %I:%M.%S%p", info);
        // fprintf(stderr, "%s, iter: %03d, cost: %lf\n", time_buffer,  b+1, total_cost/num_lines);
		#if GJu
        fprintf(stderr, "%s, iter: %03d, cost: %lf, cost2: %lf\n", time_buffer,  b+1, total_cost/num_lines, total_cost2/num_lines);
		#else
		fprintf(stderr, "%s, iter: %03d, cost: %lf\n", time_buffer,  b+1, total_cost/num_lines);
		#endif

        if (checkpoint_every > 0 && (b + 1) % checkpoint_every == 0) {
            fprintf(stderr,"    saving itermediate parameters for iter %03d...", b+1);
            save_params_return_code = save_params(b+1);
            if (save_params_return_code != 0)
                return save_params_return_code;
            fprintf(stderr,"done.\n");
        }

    }
    free(pt);
    free(lines_per_thread);
    return save_params(0);
}

int find_arg(char *str, int argc, char **argv) {
    int i;
    for (i = 1; i < argc; i++) {
        if (!scmp(str, argv[i])) {
            if (i == argc - 1) {
                printf("No argument given for %s\n", str);
                exit(1);
            }
            return i;
        }
    }
    return -1;
}

int main(int argc, char **argv) {
    int i;
    FILE *fid;
    vocab_file = malloc(sizeof(char) * MAX_STRING_LENGTH);
    input_file = malloc(sizeof(char) * MAX_STRING_LENGTH);
    save_W_file = malloc(sizeof(char) * MAX_STRING_LENGTH);
    save_gradsq_file = malloc(sizeof(char) * MAX_STRING_LENGTH);
    int result = 0;

    #if GJu
    if (DEBUG > 0) fprintf(stderr, "Startint main program\n");
    base_forms_file     = malloc(sizeof(char) * MAX_STRING_LENGTH);
    tagsets_file        = malloc(sizeof(char) * MAX_STRING_LENGTH);
    connect_file        = malloc(sizeof(char) * MAX_STRING_LENGTH);
    save_W_bf_file      = malloc(sizeof(char) * MAX_STRING_LENGTH);
    save_W_ts_file      = malloc(sizeof(char) * MAX_STRING_LENGTH);
    save_gradsq_bf_file = malloc(sizeof(char) * MAX_STRING_LENGTH);
    save_gradsq_ts_file = malloc(sizeof(char) * MAX_STRING_LENGTH);
    #endif
    
    if (argc == 1) {
        printf("GloVe: Global Vectors for Word Representation, v0.2\n");
        printf("Author: Jeffrey Pennington (jpennin@stanford.edu)\n\n");
        printf("Usage options:\n");
        printf("\t-verbose <int>\n");
        printf("\t\tSet verbosity: 0, 1, or 2 (default)\n");
        printf("\t-vector-size <int>\n");
        printf("\t\tDimension of word vector representations (excluding bias term); default 50\n");
        printf("\t-threads <int>\n");
        printf("\t\tNumber of threads; default 8\n");
        printf("\t-iter <int>\n");
        printf("\t\tNumber of training iterations; default 25\n");
        printf("\t-eta <float>\n");
        printf("\t\tInitial learning rate; default 0.05\n");
        printf("\t-alpha <float>\n");
        printf("\t\tParameter in exponent of weighting function; default 0.75\n");
        printf("\t-x-max <float>\n");
        printf("\t\tParameter specifying cutoff in weighting function; default 100.0\n");
        printf("\t-binary <int>\n");
        printf("\t\tSave output in binary format (0: text, 1: binary, 2: both); default 0\n");
        printf("\t-model <int>\n");
        printf("\t\tModel for word vector output (for text output only); default 2\n");
        printf("\t\t   0: output all data, for both word and context word vectors, including bias terms\n");
        printf("\t\t   1: output word vectors, excluding bias terms\n");
        printf("\t\t   2: output word vectors + context word vectors, excluding bias terms\n");
        printf("\t-input-file <file>\n");
        printf("\t\tBinary input file of shuffled cooccurrence data (produced by 'cooccur' and 'shuffle'); default cooccurrence.shuf.bin\n");
        printf("\t-vocab-file <file>\n");
        printf("\t\tFile containing vocabulary (truncated unigram counts, produced by 'vocab_count'); default vocab.txt\n");
        printf("\t-save-file <file>\n");
        printf("\t\tFilename, excluding extension, for word vector output; default vectors\n");
        printf("\t-gradsq-file <file>\n");
        printf("\t\tFilename, excluding extension, for squared gradient output; default gradsq\n");
        printf("\t-save-gradsq <int>\n");
        printf("\t\tSave accumulated squared gradients; default 0 (off); ignored if gradsq-file is specified\n");
        printf("\t-checkpoint-every <int>\n");
        printf("\t\tCheckpoint a  model every <int> iterations; default 0 (off)\n");
        printf("\nExample usage:\n");
        //printf("./glove -input-file cooccurrence.shuf.bin -vocab-file vocab.txt -save-file vectors -gradsq-file gradsq -verbose 2 -vector-size 100 -threads 16 -alpha 0.75 -x-max 100.0 -eta 0.05 -binary 2 -model 2\n\n");
        printf("./glove -input-file cooccurrence.shuf.bin -vocab-file vocab.txt -base-forms-file base_forms.txt -tagsets-file tagsets.txt -connect-file connect.txt -save-file vectors -save-bf-file vectors_bf -save-ts-file vectors_ts -gradsq-file gradsq -verbose 2 -vector-size 100 -threads 16 -alpha 0.75 -x-max 100.0 -eta 0.05 -binary 2 -model 2\n\n");
        result = 0;
    } else {
        if (DEBUG > 0) fprintf(stderr, "Processing program arguments\n");
        if ((i = find_arg((char *)"-verbose", argc, argv)) > 0) verbose = atoi(argv[i + 1]);
        if ((i = find_arg((char *)"-vector-size", argc, argv)) > 0) vector_size = atoi(argv[i + 1]);
        if ((i = find_arg((char *)"-iter", argc, argv)) > 0) num_iter = atoi(argv[i + 1]);
        if ((i = find_arg((char *)"-threads", argc, argv)) > 0) num_threads = atoi(argv[i + 1]);
        cost  = malloc(sizeof(real) * num_threads);
        if ((i = find_arg((char *)"-alpha", argc, argv)) > 0) alpha = atof(argv[i + 1]);
        if ((i = find_arg((char *)"-x-max", argc, argv)) > 0) x_max = atof(argv[i + 1]);
        if ((i = find_arg((char *)"-eta", argc, argv)) > 0) eta = atof(argv[i + 1]);
        if ((i = find_arg((char *)"-binary", argc, argv)) > 0) use_binary = atoi(argv[i + 1]);
        if ((i = find_arg((char *)"-model", argc, argv)) > 0) model = atoi(argv[i + 1]);
        if (model != 0 && model != 1) model = 2;
        if ((i = find_arg((char *)"-save-gradsq", argc, argv)) > 0) save_gradsq = atoi(argv[i + 1]);
        if ((i = find_arg((char *)"-vocab-file", argc, argv)) > 0) strcpy(vocab_file, argv[i + 1]);
        else strcpy(vocab_file, (char *)"vocab.txt");
        if ((i = find_arg((char *)"-save-file", argc, argv)) > 0) strcpy(save_W_file, argv[i + 1]);
        else strcpy(save_W_file, (char *)"vectors");
        if ((i = find_arg((char *)"-gradsq-file", argc, argv)) > 0) {
            strcpy(save_gradsq_file, argv[i + 1]);
            save_gradsq = 1;
        }
        else if (save_gradsq > 0) strcpy(save_gradsq_file, (char *)"gradsq");
        if ((i = find_arg((char *)"-input-file", argc, argv)) > 0) strcpy(input_file, argv[i + 1]);
        else strcpy(input_file, (char *)"cooccurrence.shuf.bin");
        if ((i = find_arg((char *)"-checkpoint-every", argc, argv)) > 0) checkpoint_every = atoi(argv[i + 1]);

        #if GJu
        cost2 = malloc(sizeof(real) * num_threads);
        if ((i = find_arg((char *)"-connect-file", argc, argv)) > 0) strcpy(connect_file, argv[i + 1]);
        else strcpy(connect_file, (char *)"connect.txt");
        if ((i = find_arg((char *)"-base-forms-file", argc, argv)) > 0) strcpy(base_forms_file, argv[i + 1]);
        else strcpy(base_forms_file, (char *)"base_forms.txt");
        if ((i = find_arg((char *)"-tagsets-file", argc, argv)) > 0) strcpy(tagsets_file, argv[i + 1]);
        else strcpy(tagsets_file, (char *)"tagsets.txt");
        if ((i = find_arg((char *)"-debug", argc, argv)) > 0) DEBUG = atoi(argv[i + 1]);
		if ((i = find_arg((char *)"-save-bf-file", argc, argv)) > 0) strcpy(save_W_bf_file, argv[i + 1]);
        //else strcpy(save_W_bf_file, (char *)"vectors_bf");
		else sprintf(save_W_bf_file,"%s_bf",save_W_file);
 		if ((i = find_arg((char *)"-save-ts-file", argc, argv)) > 0) strcpy(save_W_ts_file, argv[i + 1]);
        //else strcpy(save_W_ts_file, (char *)"vectors_ts");
		else sprintf(save_W_ts_file,"%s_ts",save_W_file);
        #endif
        if (DEBUG > 0) fprintf(stderr, "Arguments checked\nReading vocab file\n");
        
        vocab_size = 0;
        fid = fopen(vocab_file, "r");
        if (fid == NULL) {fprintf(stderr, "Unable to open vocab file %s.\n",vocab_file); return 1;}
        while ((i = getc(fid)) != EOF) if (i == '\n') vocab_size++; // Count number of entries in vocab_file
        fclose(fid);

        #if GJu
        if (DEBUG > 0) fprintf(stderr, "Allocating memory for word_bf_ts.\n");
        long long connect_size = 0, a; // connect_size should be same as vocab_size
        a = posix_memalign((void **)&word_bf_ts, 128, 2 * vocab_size * sizeof(long long));
        if (word_bf_ts == NULL) {
            fprintf(stderr, "Error allocating memory for word_bf_ts\n");
            exit(1);
        }
        if (DEBUG > 0) fprintf(stderr, "Reading connect file\n");
        fid = fopen(connect_file, "r");
        if (fid == NULL) {fprintf(stderr, "Unable to open connect file %s.\n",connect_file); return 1;}

        for (i = 0; i < vocab_size; i++) {
            if (fscanf(fid,"%lld %lld", &word_bf_ts[2 * i], &word_bf_ts[2 * i  + 1])  < 2) { // nie udalo sie :(
                fprintf(stderr, "Connect file has different number of lines than vocab file\n");
                exit(1);
            }
        }
        fclose(fid);
        

        if (DEBUG > 0) fprintf(stderr, "Reading base forms file\n");
        base_forms_size = 0;
        fid = fopen(base_forms_file, "r");
        if (fid == NULL) {fprintf(stderr, "Unable to open base forms file %s.\n",base_forms_file); return 1;}
        while ((i = getc(fid)) != EOF) if (i == '\n') base_forms_size++; // Count number of entries in base forms file
        fclose(fid);

        if (DEBUG > 0) fprintf(stderr, "base_forms_size = %lld\nReading tagsets file\n", base_forms_size);

		tagsets_size = 0;
        fid = fopen(tagsets_file, "r");
        if (fid == NULL) {fprintf(stderr, "Unable to open tagsets file %s.\n",tagsets_file); return 1;}
        while ((i = getc(fid)) != EOF) if (i == '\n') tagsets_size++; // Count number of entries in tagsets_file
        fclose(fid);
		// tasets file might consist only of empty tagset, then tagsets_size will be 0
		tagsets_size += (tagsets_size == 0);
        if (DEBUG > 0) fprintf(stderr, "tagsets_size = %lld\n", tagsets_size);

        // DO USUNIECIA, TYLKO TEST
        if (DEBUG > 1) {
            int ii, ii2;
            fprintf(stderr, "word_bf_ts examples:\n");
            for (ii = 0; ii < 20; ii++)
                fprintf(stderr, "%d: %lld, %lld\n", ii, word_bf_ts[2*ii + 0], word_bf_ts[2*ii + 1]);
        }

        #endif

        if (DEBUG > 0) fprintf(stderr, "Starting training\n");
        result = train_glove();
        free(cost);
        #if GJu
        free(cost2);
        #endif        
    }
    free(vocab_file);
    free(input_file);
    free(save_W_file);
    free(save_gradsq_file);

    #if GJu
    free(base_forms_file);
    free(tagsets_file);
    free(save_W_bf_file);
    free(save_W_ts_file);
    free(save_gradsq_bf_file);
    free(save_gradsq_ts_file);
    #endif

    return result;
}
