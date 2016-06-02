#!/bin/bash

build/glove -save-file vectors -threads 12 -input-file cooccurrence.shuf.bin -x-max 100 -iter 15 -vector-size 100 -binary 2 -vocab-file vocab.txt -verbose 2 -debug 2 -connect-file ../scripts/connect.txt -base-forms-file ../scripts/base_forms.txt -tagsets-file ../scripts/tagsets.txt

