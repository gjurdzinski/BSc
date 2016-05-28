#!/bin/bash

# usage instructions:
# $ ./create_corpus.sh <source file> <dest file> <size in bytes>
# example:
# $ ./create_corpus.sh plwiki-20160203-pages-articles.clean_phrases.txt.gz corpus 10000000

if [ "$#" -ne 3 ]; then
	./create_corpus.sh plwiki-20160203-pages-articles.clean_phrases.txt.gz corpus 10000000
	#echo "Usage: ./create_corpus.sh source_file dest_file size_in_bytes"
else
	zcat $1 | head -c $3 > temp_create_corpus
	tr '_' ' ' < temp_create_corpus > $2
	rm temp_create_corpus
fi

