import pathlib
import re as _re

p = pathlib.Path('/home/ginarks/.gintools/gintools/web.py')
t = p.read_text()
T = chr(9)
NL = chr(10)

helper_lines = [
    'def _dechunk(body):',
    T + '"""Decode chunked transfer-encoding body."""',
    T + 'out = []',
    T + 'while body:',
    T + T + 'idx = body.find("' + chr(92) + 'r' + chr(92) + 'n")',
    T + T + 'if idx < 0:',
    T + T + T + 'break',
    T + T + 'try:',
    T + T + T + 'size = int(body[:idx].split(";", 1)[0], 16)',
    T + T + 'except ValueError:',
    T + T + T + 'break',
    T + T + 'if size == 0:',
    T + T + T + 'break',
    T + T + 'out.append(body[idx + 2:idx + 2 + size])',
    T + T + 'body = body[idx + 2 + size:]',
    T + T + 'if body.startswith("' + chr(92) + 'r' + chr(92) + 'n"):',
    T + T + T + 'body = body[2:]',
    T + T + 'return "".join(out)',
    '',
    '',
]
helper = NL.join(helper_lines)

anchor = 'def _ddg_search_tor(query, max_results=5):'
assert t.count(anchor) == 1
t = t.replace(anchor, helper + anchor)

# Now replace the response-handling lines inside _ddg_search_tor
# Old block:
#  raw = resp.decode("utf-8", errors="replace")
#  sep = raw.find("\r\n\r\n")
#  html = raw[sep + 4:] if sep >= 0 else raw
old_block = (
    T + 'raw = resp.decode("utf-8", errors="replace")' + NL +
    T + 'sep = raw.find("' + chr(92) + 'r' + chr(92) + 'n' + chr(92) + 'r' + chr(92) + 'n")' + NL +
    T + 'html = raw[sep + 4:] if sep >= 0 else raw'
)
new_block = (
    T + 'raw = resp.decode("utf-8", errors="replace")' + NL +
    T + 'sep = raw.find("' + chr(92) + 'r' + chr(92) + 'n' + chr(92) + 'r' + chr(92) + 'n")' + NL +
    T + 'headers = raw[:sep] if sep >= 0 else ""' + NL +
    T + 'html = raw[sep + 4:] if sep >= 0 else raw' + NL +
    T + 'if "transfer-encoding: chunked" in headers.lower():' + NL +
    T + T + 'html = _dechunk(html)'
)
assert old_block in t, 'old_block not found'
t = t.replace(old_block, new_block)

p.write_text(t)
import ast
ast.parse(t)
print('fixed + syntax OK')