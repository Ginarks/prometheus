import pathlib
p = pathlib.Path('/home/ginarks/.gintools/data/fix_web_tor.py')
L = p.read_text().splitlines(True)
# find broken line
for i, l in enumerate(L):
    if l.rstrip() == 't = t[:start] + new':
        L[i] = 't = t[:start] + new_fn + t[end:]' + chr(10)
        print('fixed line', i + 1)
        break
p.write_text(''.join(L))
# remove the duplicate appended lines at end if present
txt = p.read_text()
dup = 't = t[:start] + new_fn + t[end:]'
# count occurrences of assignment; keep first, drop later duplicate block
lines = txt.splitlines(True)
count = sum(1 for l in lines if l.strip() == dup)
print('assignments:', count)
if count > 1:
    out = []
    seen = False
    for l in lines:
        if l.strip() == dup:
            if seen:
                continue
            seen = True
        out.append(l)
    p.write_text(''.join(out))
    print('dedup done')
import ast
ast.parse(p.read_text())
print('script syntax OK')