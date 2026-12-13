import pathlib

p = pathlib.Path('/home/ginarks/.gintools/gintools/web.py')
t = p.read_text()
NL = chr(10)
old = '        search_q = " ".join(parts[2:] if lang else parts[1:])'
new = ('        if lang:' + NL +
       '            search_q = " ".join(parts[2:])' + NL +
       '        else:' + NL +
       '            search_q = q')
assert t.count(old) == 1, 'match count: %d' % t.count(old)
p.write_text(t.replace(old, new))

import ast
ast.parse(p.read_text())
print('fixed + syntax OK')