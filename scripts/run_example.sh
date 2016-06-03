#!/bin/bash
echo 'python get_forms.py ../polimorfologik/polimorfologik-2.1-lowercase.txt ../GloVe/vocab.txt base_forms.txt tagsets.txt connect.txt 2 2> not_found.txt'
echo ''
python get_forms.py ../polimorfologik/polimorfologik-2.1-lowercase.txt ../GloVe/vocab.txt base_forms.txt tagsets.txt connect.txt 2 2> not_found.txt
