#!/bin/bash

cp ../GloVe/vocab.txt _temp.txt
cut -f 1 -d ' ' _temp.txt > base_forms_fake.txt
rm _temp.txt
touch tagsets_fake.txt
python foo.py $1

