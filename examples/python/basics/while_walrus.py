import io

f = io.StringIO("line1\nline2\n")
# := 让"读一次、判断一次"写在条件里，避免在循环前和循环末尾各写一遍 readline()
while (line := f.readline()):
    print(repr(line))
print("readline() 读到末尾返回:", repr(f.readline()))
