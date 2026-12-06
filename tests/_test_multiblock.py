from gintools import tools

r1 = tools.dispatch("[tool] ls ~/.gintools\n[tool] recall hyprsunset")
sep = "\n---\n"
print("R1 type:", type(r1).__name__, "| has separator:", sep in (r1 or ""))
head = (r1 or "")[:60].replace("\n", " / ")
print("R1 head:", head)
r2 = tools.dispatch("just chatting, no tool blocks")
print("R2 (no tools) ->", r2)
