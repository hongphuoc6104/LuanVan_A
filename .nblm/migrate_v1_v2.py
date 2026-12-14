"""One-off migration v1 -> v2: move memory sources out of the docs notebook."""
import json, re, sys
sys.path.insert(0, "/home/hongphuoc/.gemini/config/plugins/notebooklm/bin")
import nblm_memory as m

p = m.Project.find()
MEM, DOCS = p.nbs["memory"]["id"], p.nbs["docs"]["id"]

# 1) remove test label "PLAN" (created while probing the API)
labs = p.labels(MEM, refresh=True)
if "PLAN" in labs:
    m.run(["label", "delete", labs["PLAN"]["id"], "-n", MEM, "-y"])
    p.labels(MEM, refresh=True)

# 2) old [INDEX] log lines -> "[INDEX] Log 2026-12"
docs_src = p.sources(DOCS, refresh=True)
old_index = next((sid for sid, s in docs_src.items() if s["title"] == "[INDEX] Project Memory Index"), None)
log_lines = []
if old_index:
    txt = p.fulltext(DOCS, old_index)
    log_lines = [l.strip() for l in txt.splitlines() if re.match(r"^\s*-?\s*2026-\d\d-\d\d \d\d:\d\d", l.strip())]
title = "[INDEX] Log 2026-12"
if not p.by_title(MEM, title):
    body = f"# {title}\n\nChronological log of every memory save.\n\n" + \
        "\n".join(l if l.startswith("-") else f"- {l}" for l in log_lines) + "\n"
    sid = p.add_text(MEM, title, body)
    p.remember(MEM, sid, title, "INDEX", len(body))
    p.tag(MEM, sid, "INDEX", None)

# 3) label migrated sources by kind (+ status for DECISION)
for sid, s in p.sources(MEM, refresh=True).items():
    k = re.match(r"^\[(\w+)\]", s["title"])
    if not k or k.group(1) not in m.KINDS:
        continue
    kind = k.group(1)
    p.remember(MEM, sid, s["title"], kind)
    status = "accepted" if kind == "DECISION" else None
    p.tag(MEM, sid, kind, status)
    print("tagged", kind, s["title"], status or "")

# 4) delete memory sources from the docs notebook (user approved)
for sid, s in list(p.sources(DOCS, refresh=True).items()):
    if re.match(r"^\[(INDEX|CHAT|PLAN|ISSUE|BUG|DECISION|EXP|DOC|CODE|NOTE)\]", s["title"]):
        m.run(["source", "delete", sid, "-n", DOCS, "-y"])
        p.forget(DOCS, sid)
        print("deleted from docs:", s["title"])
p.index_line("migrated v1 -> v2: memory sources moved to memory notebook; docs notebook = references only")
print(json.dumps({"memory": len(p.sources(MEM, refresh=True)), "docs": len(p.sources(DOCS, refresh=True))}))
