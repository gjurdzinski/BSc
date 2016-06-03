import sys
import codecs

if len(sys.argv) < 5:
	sys.exit("Usage: " + sys.argv[0] + " vocab connect_file vectors_bf vectors_ts\n")

vocab_file      = sys.argv[1]
connect_file    = sys.argv[2]
vectors_bf_file = sys.argv[3]
vectors_ts_file = sys.argv[4]

vocab = [""]
connect = [(0,0)]
vectors_bf = [[]]
vectors_ts = [[]]

def get_vocab():
	global vocab_file, vocab
	for line in codecs.open(vocab_file, 'r', encoding='utf-8'):
		vocab += [line.split(' ')[0]]

def get_connect():
	global connect_file, connect
	for line in codecs.open(connect_file, 'r', encoding='utf-8'):
		line_spl = line.split(' ')
		connect += [(int(line_spl[0]), int(line_spl[1]))]

def get_vectors():
	global vectors_bf_file, vectors_bf, vectors_ts_file, vectors_ts
	for line in codecs.open(vectors_bf_file, 'r', encoding='utf-8'):
		vectors_bf += [map(float, line.split(' ')[1:])]
	for line in codecs.open(vectors_ts_file, 'r', encoding='utf-8'):
		vectors_ts += [map(float, line.split(' ')[1:])]


def write_vectors():
	global vectors_bf, vectors_ts, vocab, connect
	for it in [('vectors_bf_words.txt', 0, vectors_bf), ('vectors_ts_words.txt', 1, vectors_ts)]:
		with codecs.open(it[0], 'w', encoding='utf-8') as out:
			for i in xrange(1, len(vocab)):
				out.write(vocab[i])
				for x in it[2][connect[i][it[1]]]:
					out.write(' ' + str(x))
				out.write('\n')

print 'Reading vocab file'
get_vocab()
print 'Reading connect file'
get_connect()
print 'Reading vectors files'
get_vectors()
print 'Writing to files'
write_vectors()
