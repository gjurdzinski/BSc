#!/bin/bash

build/glove -save-file vectors -threads 12 -input-file cooccurrence.shuf.bin -x-max 10 -iter 50 -vector-size 100 -binary 2 -vocab-file vocab.txt -verbose 2 -debug 1 -connect-file ../scripts/connect_fake.txt -base-forms-file ../scripts/base_forms_fake.txt -tagsets-file ../scripts/tagsets_fake.txt

#build/glove -save-file vectors -threads 12 -input-file cooccurrence.shuf.bin -x-max 10 -iter 50 -vector-size 100 -binary 2 -vocab-file vocab.txt -verbose 2 
