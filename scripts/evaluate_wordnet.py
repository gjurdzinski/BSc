# -*- coding: utf-8 -*-
# Skrypt uruchamia testowanie wektorów na Słowosieci
# Uruchamianie:
# python evaluate_vectors.py bhtsne_path word_bf_ts vectors_path results_file
# vectors_path powinno być ścieżką do folderu zawierającego foldery
# vectors_n (gdzie n jest liczbą przebiegającą vectors_sizes,
# zdefiniowane poniżej)

import numpy as np
from sklearn.decomposition import PCA
from collections import OrderedDict
import cPickle as pickle
import codecs

import sys

if len(sys.argv) == 1:
	bhtsne_path = '/pio/scratch/1/i265983/bhtsne'
	word_bf_ts_file = '/pio/scratch/1/i265983/BSc/GloVe/corpus_and_stuff/word_bf_ts.txt'
	vectors_path = '/pio/scratch/1/i265983/BSc/GloVe/'
	results_file = 'wordnet_results.txt'
else:
	bhtsne_path = sys.argv[1]
	word_bf_ts_file = sys.argv[2]
	vectors_path = sys.argv[3]
	results_file = sys.argv[4]

import os
sys.path.append(os.path.abspath(bhtsne_path))
import bhtsne

vectors_sizes = [50, 100, 200, 300]
closest_words_numbers = [5, 10, 15, 20]

# ------------------------------ VECTORS UTILS ------------------------------
def read_vectors(fname, limit_num=None):
    V = OrderedDict()
    with codecs.open(fname,'r','utf-8') as f:
        if not len(next(f).strip().split()) == 2:
            f.seek(0)
        for num, line in enumerate(f):
            if limit_num and num >= limit_num:
                break
            line = line.strip().split()
            V[line[0]] = np.array([float(i) for i in line[1:]])
    return V

def find_closest(V, v, k=10):
    norm = np.linalg.norm
    v = v / norm(v)
    dists = [np.dot(v, vv) / norm(vv) for vv in V.values()]
    keys = V.keys()
    nearest = np.argsort(dists)[-k:]
    nearest = nearest[::-1]
    return [(keys[n], dists[n]) for n in nearest]


# ------------------------------ PREPARING CONNECT ------------------------------
print 'PREPARING CONNECT'
word_bf_ts = [[]]
word_num = {}
i = 1
for line in codecs.open(word_bf_ts_file, 'r', encoding='utf-8'):
    spl = line.split(' ')
    word_bf_ts += [ map(lambda s: s.strip(), spl) ]
    word_num[spl[0]] = i
    i += 1


# ------------------------------ WORDNET UTILS (GET_SYNSET, AVG_DIST, ...) ------------------------------
from nltk.corpus import wordnet as wn

def get_synset(word):
    # getting base form of word
    word = word_bf_ts[word_num[word]][0]
    return wn.synsets(word)[0]

def avg_dist(word, words_list):
    word_synset = get_synset(word)
    num_found = 0
    dist_sum = 0
    for w in words_list:
        try:
            w_synset = get_synset(w)
            num_found += 1
            dist_sum += word_synset.shortest_path_distance(w_synset)
        except:
            pass
    return (dist_sum, num_found)

words_popular = [u'kot', u'koń', u'pies', u'rycerz', u'dom', u'samochód', u'rower', u'pokój', u'polska', u'rosja',
                 u'anglia', u'komputer', u'telewizor', u'telefon', u'drzewo', u'kwiat', u'liść', u'zeszyt', u'matka',
                 u'ojciec', u'brat', u'siostra', u'babcia', u'dziadek', u'zegarek', u'fizyka', u'chemia', u'matematyka',
                 u'człowiek', u'dziecko', u'żołnierz', u'polityk', u'prawnik', u'miasto', u'kraj', u'okulary', u'zamek',
                 u'kubek', u'talerz', u'nóż', u'słoń', u'lew', u'warszawa', u'program', u'rok', u'jechać', u'skakać',
                 u'biec', u'jeść', u'niebieski', u'żółty', u'zielony', u'czerwony', u'myśleć', u'ładny', u'pić',
                 u'ciężki', u'język', u'formalny', u'polski', u'zewnętrzny', u'położyć', u'dziękować', u'działać',
                 u'skończyć', u'wysoki', u'leżeć', u'prawdopodobny', u'kolorowy', u'powstać', u'dzielić', u'budować',
                 u'zmieniać', u'wolny']
words_rare = [u'malezja', u'tajlandia', u'algieria', u'cmentarz', u'struga', u'antykwariat', u'popiersie', u'skorupiak',
              u'ssak', u'mięczak', u'tkanina', u'schorzenie', u'stokrotka', u'fiołek', u'postrzał', u'sztab',
              u'batalion', u'dywizja', u'barszcz', u'portfel', u'meteorologia', u'kamienica', u'konkluzja', u'cynk',
              u'osadnik', u'uchodźca', u'chałupa', u'dzielnica', u'pijak', u'kobieciarz', u'pocztówka', u'broszura',
              u'galera', u'frachtowiec', u'telegram', u'medalion', u'montaż', u'myśliciel', u'panteizm', u'protestantyzm',
              u'szyszka', u'talmud', u'doktryna', u'hedonizm', u'korpus', u'modernizm', u'urojenie', u'zgrzyt',
              u'dmuchać', u'drożdżowy', u'partyjny', u'dwuznaczny', u'magnetyczny', u'fotograficzny', u'gangsterski',
              u'gromadzić', u'ciążyć', u'władać', u'dowodzić', u'złożoność', u'obliczeniowy', u'luksemburski',
              u'mistyczny', u'ekstremalny']

def evaluate_vectors(n=10):
    global words_popular, words_rare
    pop = map(
        lambda w: avg_dist(w, map(lambda t: t[0], find_closest(V, V[w], k=n))),
        words_popular
    )
    rar = map(
        lambda w: avg_dist(w, map(lambda t: t[0], find_closest(V, V[w], k=n))),
        words_rare
    )
    return pop, rar


# ------------------------------ MAIN PROGRAM ------------------------------
print 'EVALUATING VECTORS'
with codecs.open(results_file, 'w', encoding='utf-8') as out:
	for vectors_size in vectors_sizes:
		for vectors_type in ['_weighted_bf', '_sumall', '_words', '', '_weighted_4_2_4', '_weighted_4_3_3', '_weighted_3_3_4', '_weighted_5_2_3', '_weighted_5_3_2', '_weighted_bf']:
			print 'LOADING VECTORS FROM: ' + vectors_path + 'vectors_' + str(vectors_size) + '/vectors' + vectors_type + '.txt'
			V = read_vectors(vectors_path + 'vectors_' + str(vectors_size) + '/vectors' + vectors_type + '.txt')
			V2d = np.array(list(bhtsne.bh_tsne(np.asarray(V.values()[:2500]), verbose=False)))

			out.write('RESULTS FOR ' + vectors_path + 'vectors_' + str(vectors_size) + '/vectors' + vectors_type + '.txt\n')
			for n in closest_words_numbers:
				print '\tEVALUATING VECTORS FOR n = ' + str(n)
				out.write('\tTesting ' + str(n) + ' closes words\n')
				pop_res, rare_res = evaluate_vectors()
				popular = float(sum(map(lambda x: x[0],  pop_res))) / sum(map(lambda x: x[1],  pop_res))
				rare    = float(sum(map(lambda x: x[0], rare_res))) / sum(map(lambda x: x[1], rare_res))
				out.write('\t\tResult for popular: ' + str(popular) + '\n\t\tResult for rare:    ' + str(rare) + '\n')
				overall = float(sum(map(lambda x: x[0], pop_res + rare_res))) / sum(map(lambda x: x[1], pop_res + rare_res))
				out.write('\t\tResult overall:     ' + str(overall) + '\n')
