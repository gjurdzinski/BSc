i = 1
for line in open('temp.txt', 'r'):
	while i != int(line):
		print i
		i += 1
	i += 1

