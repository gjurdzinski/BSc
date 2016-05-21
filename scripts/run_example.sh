#!/bin/bash
echo './get_forms.py ~/Documents/polimorfologik-2.1-lowercase.txt ../GloVe/vocab.txt base_forms.txt tagsets.txt connect.txt 3 2> not_found.txt'
echo ''
./get_forms.py ~/Documents/polimorfologik-2.1-lowercase.txt ../GloVe/vocab.txt base_forms.txt tagsets.txt connect.txt 3 2> not_found.txt
