import sys
import codecs

if len(sys.argv) < 4:
	sys.exit("Usage: " + sys.argv[0] + " polimorf vocab_in vocab_out\n")

polimorf  = sys.argv[1]
vocab_in  = sys.argv[2]
vocab_out = sys.argv[3]

words = []

def read_vocab():
	i = 1
	
