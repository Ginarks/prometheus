import re

src = open("/home/ginarks/.gintools/gintools/routing.py").read()
pat_src = src[src.index("ESCALATE_PATTERNS") : src.index("def resolve_model")]
ns = {"re": re}
exec(pat_src, ns)
P = ns["ESCALATE_PATTERNS"]


def hit(t):
    return any(p.search(t.lower()) for p in P)


cases = {
    "kill the ollama process": True,
    "pkill node": True,
    "skill issue, fix the skill": False,
    "rm the old logs": True,
    "format this table": False,
    "term changed my opinion": False,
    "git commit and push": False,
    "git status looks fine": False,
    "systemctl restart hyprsunset": True,
    "restart the session": False,
    "truncate this column": True,
    "drop table users": True,
}
ok = True
for t, exp in cases.items():
    got = hit(t)
    mark = "OK  " if got == exp else "FAIL"
    if got != exp:
        ok = False
    print(f"{mark} {t!r} -> {got}")
print("ALL PASS" if ok else "SOME FAILED")
