# Scripts creates file with weightes sums of vectors

import codecs
import numpy as np
import sys

if len(sys.argv) < 6:
	sys.exit('Usage: ' + sys.argv[0] + 'connect vectors vectors_bf vectors_ts vectors_result [weight_bf weight_ts weight_regular_glove]')

connect_file = sys.argv[1]
v_file    = sys.argv[2]
v_bf_file = sys.argv[3]
v_ts_file = sys.argv[4]
v_sumall_file = sys.argv[5]

w_bf = float(sys.argv[6])
w_ts = float(sys.argv[7])
w_old= float(sys.argv[8])

# get connect
connect = [[]]
for line in open(connect_file, 'r'):
	connect += [map(int, line.split(' '))]

print 'connect.txt read'

# get vectors
v_bf = [np.array([])]
v_ts = [np.array([])]
for line in codecs.open(v_bf_file, 'r', encoding='utf-8'):
	v_bf += [np.array(map(float, line.split(' ')[1:]))]
for line in codecs.open(v_ts_file, 'r', encoding='utf-8'):
	v_ts += [np.array(map(float, line.split(' ')[1:]))]

print 'vectors for bf and ts read'

with codecs.open(v_sumall_file, 'w', encoding='utf-8') as out:
	i = 1
	for line in codecs.open(v_file, 'r', encoding='utf-8'):
		spl = line.split(' ')
		out.write(spl[0] + ' ' + ' '.join(map(str, (w_bf * v_bf[connect[i][0]] + w_ts * v_ts[connect[i][1]] + w_old * np.array(map(float, spl[1:]))))) + '\n')
		i += 1
print 'DONE'
