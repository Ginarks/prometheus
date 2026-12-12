import pathlib
p = pathlib.Path("/home/ginarks/.gintools/loop.py")
L = p.read_text().splitlines(True)
NL = chr(10)
B = chr(93)
Q = chr(91)
new = chr(32) * 2 + Q + "tool" + B + " forget <terms>" + NL
L.insert(535, new)
p.write_text("".join(L))
print("patched")