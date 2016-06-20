# arguments: polimorf vocab base_forms tagsets connect [verbose]
# polimorf		--  file with polimorf dictionary
# vocab			--  file with vocabulary from corpus (as one created by
#				   GloVe)
# base_forms	--  name of output file to write base forms to
# tagsets		--  name of outpur file to write tagsets to
# connect		--  file that in i-th line has numbers of lines of base form
#				   and tagset of i-th word in vocab file
# verbose		--	0 for no output, 1 for errors only (word not found),
#					2 for steps of script and progress, 3 for examples
# 
# So i-th line of connect file has following form:
# <base form line number> <tagset line number>
# Example:
# python get_forms.py ../polimorfologik/polimorfologik-2.1-lowercase.txt ../GloVe/vocab.txt base_forms.txt tagsets.txt connect.txt 2 2> not_found.txt

import sys
import codecs

if len(sys.argv) < 6:
	sys.exit("Usage: " + sys.argv[0] + " polimorf vocab_file base_forms tagsets connect [verbose]\n")

polimorf = sys.argv[1]
vocab = sys.argv[2]
base_forms_file = sys.argv[3]
tagsets_file = sys.argv[4]
connect_file = sys.argv[5]
if len(sys.argv) >= 7:
	verbose = int(sys.argv[6])
else:
	verbose = 0

words = []      # words from vocab file
base_forms = {} # base form : its number
tagsets = {}    # tagset : its number
connect = []    # info for connect file


def create_list():
	"""
	fills in list 'words' with pairs (word, line number) for all words
	in vocab (each line of vocab has form
	"word number_of_occurences")
	"""
	i = 1
	for line in codecs.open(vocab, 'r', encoding='utf-8'):
		words.append( (line.split(' ')[0], i) )
		i += 1
	words.sort()


def proceed_line(line_s, i):
	if line_s[0] not in base_forms:
		base_forms[line_s[0]] = len(base_forms) + 1
	base_form_nr = base_forms[line_s[0]]
	
	if line_s[2] not in tagsets:
		tagsets[line_s[2]] = len(tagsets) + 1
	tagset_nr = tagsets[line_s[2]]
	
	connect.append( (words[i][1], base_form_nr, tagset_nr) )


def print_progress(i):
	if verbose > 1 and i % 100 == 0:
		sys.stdout.write("\r" + " " * 20)
		sys.stdout.write("\rProgress: " + str(float(i) / len(words) * 100)[:5] + "%")
		sys.stdout.flush()

def find_forms():
	"""
	fills in structures with base forms and tagsets
	"""
	i = 0
	sys.stdout.write("Progress: " + str(float(i) / len(words) * 100)[:5] + "%")
	for line in codecs.open(polimorf, 'r', encoding='utf-8'):
		line_s = (line[:-1]).split(";")

		while words[i][0] < line_s[1]:
			if verbose > 0:
				sys.stderr.write("Form not found for: " + words[i][0].encode(encoding='ascii', errors='replace') + " (at " + line_s[1].encode(encoding='ascii', errors='replace') + ")\n")
			proceed_line([words[i][0], words[i][0], ""], i)
			
			i += 1
			print_progress(i)
			if i == len(words):
				break
		if i == len(words):
			break

		if words[i][0] == line_s[1]:
			proceed_line(line_s, i)
			i += 1
			print_progress(i)
			if i == len(words):
				break

	while i < len(words):
		proceed_line([words[i][0], words[i][0], ""], i)
		i += 1
		print_progress(i)

	sys.stdout.write("\r" + " " * 20)
	sys.stdout.write("\rProgress: 100%")
	sys.stdout.flush()
	print ""


def write_files():
	"""
	writes data to files
	"""
	with codecs.open(base_forms_file, 'w', encoding='utf-8') as bf:
		for el in sorted(base_forms, key=base_forms.__getitem__):
			bf.write(el + "\n")
	with codecs.open(tagsets_file, 'w', encoding='utf-8') as t:
		for el in sorted(tagsets, key=tagsets.__getitem__):
			t.write(el + "\n")
	with codecs.open(connect_file, 'w', encoding='utf-8') as c:
		for el in sorted(connect):
			c.write(str(el[1]) + " " + str(el[2]) + "\n")



if verbose > 1:
	print "Program started, creating list"
create_list()

if verbose > 1:
	print "List of words created, looking for forms"
if verbose > 2:
	print "First 20 elements of words list:", words[:20]

find_forms()

if verbose > 2:
	print "base_forms examples:"
	i = 0
	for key, value in base_forms.iteritems():
		print "\t", key, ":", value
		i += 1
		if i == 5:
			break
	print "tagsets examples:"
	i = 0
	for key, value in tagsets.iteritems():
		print "\t", key, ":", value
		i += 1
		if i == 5:
			break
	print "connect:", connect[:20]
if verbose > 1:
	print "Words base forms and tagsets found, writing to files"

write_files()

if verbose > 1:
	print "Files filled in"
