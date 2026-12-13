import pathlib
p = pathlib.Path('/home/ginarks/.gintools/gintools/web.py')
lines = p.read_text().splitlines(True)
NL = chr(10)
for i, l in enumerate(lines):
    if l == 'except Exception as e:' + NL:
        lines[i] = '    except Exception as e:' + NL
        print('fixed line ' + str(i + 1))
        break
p.write_text(''.join(lines))
import ast
ast.parse(''.join(lines))
print('syntax OK')