#!/bin/bash

# usage instructions:
# $ ./create_corpus.sh <source file> <dest file> <size in bytes>
# example:
# $ ./create_corpus.sh plwiki-20160203-pages-articles.clean_phrases.txt.gz corpus 10000000

if [ "$#" -ne 3 ]; then
	echo "Usage: ./create_corpus.sh source_file dest_file size_in_bytes"
else
	zcat $1 | head -c $3 > $2
	sed -i -e 's/_/\ /g' $2
fi

