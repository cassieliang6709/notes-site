i = 0
while i < 3:
    print(i)
    i += 1
print('done')

i = 0
while i < 10:
    i += 1
    if i % 2 == 0:
        continue
    if i > 7:
        break
    print(i, end=" ")
print()
