import codecs
import numpy as np
import sys

if len(sys.argv) < 5:
	sys.exit('Usage: ' + sys.argv[0] + ' vectors vectors_bf vectors_ts vectors_sumall')

v_file    = sys.argv[1]
v_bf_file = sys.argv[2]
v_ts_file = sys.argv[3]
v_sumall_file = sys.argv[4]

w_bf = float(sys.argv[5])
w_ts = float(sys.argv[6])
w_old= float(sys.argv[7])

# get connect
connect = [[]]
for line in open('/pio/scratch/1/i265983/BSc/GloVe/corpus_and_stuff/connect.txt', 'r'):
	connect += [map(int, line.split(' '))]

print 'connect.txt read'
print len(connect)

# get vectors
v_bf = [np.array([])]
v_ts = [np.array([])]
for line in codecs.open(v_bf_file, 'r', encoding='utf-8'):
	v_bf += [np.array(map(float, line.split(' ')[1:]))]
for line in codecs.open(v_ts_file, 'r', encoding='utf-8'):
	v_ts += [np.array(map(float, line.split(' ')[1:]))]

print 'vectors for bf and ts read'
print len(v_bf), len(v_ts)

with codecs.open(v_sumall_file, 'w', encoding='utf-8') as out:
	i = 1
	for line in codecs.open(v_file, 'r', encoding='utf-8'):
		spl = line.split(' ')
		out.write(spl[0] + ' ' + ' '.join(map(str, (w_bf * v_bf[connect[i][0]] + w_ts * v_ts[connect[i][1]] + w_old * np.array(map(float, spl[1:]))))) + '\n')
		i += 1
print 'DONE'
