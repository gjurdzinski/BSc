import sys
with open('connect_fake.txt', 'w') as out:
	for i in xrange(int(sys.argv[1])):
		out.write(str(i+1) + ' ' + str(1) + '\n')

