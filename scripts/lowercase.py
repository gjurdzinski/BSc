#!/home/grzegorz/ProgramFiles/anaconda2/bin/python

import codecs
import sys

if len(sys.argv) < 3:
	sys.exit("Usage: " + sys.argv[0] + " polimorf output_file\n")

polimorf = sys.argv[1]
p_lower = sys.argv[2]

i = 0
with codecs.open(p_lower, 'w', encoding='utf-8') as p:
	for line in codecs.open(polimorf, 'r', encoding='utf-8'):
		if i % 500 == 0:
			sys.stdout.write("\r" + " " * 20)
			sys.stdout.write("\rProgress: " + str(float(i) / 4811853 * 100)[:5] + "%")
			sys.stdout.flush()
		i += 1
		p.write(line.lower())

sys.stdout.write("\r" + " " * 20)
sys.stdout.write("\rProgress: " + str(float(i) / 4811853 * 100)[:5] + "%\n")
sys.stdout.flush()
