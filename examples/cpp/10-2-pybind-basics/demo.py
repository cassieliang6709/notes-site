import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "build"))
import basics

print(basics.add(2, 3), basics.add(a=10))
c = basics.Counter("clicks")
c.add(3); c.add(4)
print(c, c.total, c.history())
try:
    basics.add("2", 3)
except TypeError as e:
    print("TypeError:", str(e).splitlines()[0])

# history() 返回的是 vector 拷贝出的新 list，改它不影响 C++ 对象
d = basics.Counter("copy"); d.add(1)
h = d.history(); h.append(99)
print(h, d.history())
