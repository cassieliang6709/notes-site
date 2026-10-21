import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "build"))
import basics

print("loaded from:", pathlib.Path(basics.__file__).name)
print(basics.add(2, 3), basics.add(a=10))
c = basics.Counter("clicks"); c.add(3); c.add(4)
print(c, c.total, c.history())
