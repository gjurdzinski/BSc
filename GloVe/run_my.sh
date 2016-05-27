#!/bin/bash

build/glove -save-file vectors -threads 8 -input-file cooccurrence.shuf.bin -x-max 10 -iter 15 -vector-size 50 -binary 2 -vocab-file vocab.txt -verbose 2 -debug 0 -connect-file ../scripts/connect.txt -base-forms-file ../scripts/base_forms.txt -tagsets-file ../scripts/tagsets.txt

