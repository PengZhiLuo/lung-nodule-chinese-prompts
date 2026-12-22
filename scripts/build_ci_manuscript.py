"""Assemble Clinical Imaging submission manuscript from template + generated tables; report word/char counts."""
import json, re
from pathlib import Path

PKG = Path(r"C:\Users\LPZ\Desktop\肺结节中文提示词评测_研究包\92_ClinicalImaging投稿")
WS = Path(r"C:\Users\LPZ\WorkBuddy\2026-12-20-14-26-46")
tpl = (PKG / "ci_template.md").read_text(encoding="utf-8")
tables = json.loads((WS / "ci_tables.json").read_text(encoding="utf-8"))


def words(text):
    return [t for t in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9\u4e00-\u9fff]", t)]


s = tpl
s = s.replace("{{TABLE1}}", tables["table1"]).replace("{{TABLE2}}", tables["table2"]).replace("{{TABLE3}}", tables["table3"]).replace("&lt;", "<")

# abstract word count
ab = s.split("# Abstract", 1)[1].split("**Precis", 1)[0]
ab = ab.replace("---", " ")
ab_clean = re.sub(r"\*\*(Purpose|Methods|Results|Conclusion):\*\*", "", ab)
abstract_wc = len(words(ab_clean))

# main text word count (from "## 1. Introduction" to the line before "---\n\n## CRediT")
main = s.split("## 1. Introduction", 1)[1].split("## CRediT authorship contribution statement", 1)[0]
main = main.rsplit("---", 1)[0]
main_wc = len(words(main))

s = s.replace("{{ABSTRACT_WC}}", str(abstract_wc)).replace("{{MAIN_WC}}", str(main_wc))
out = PKG / "06_论文_ClinicalImaging投稿版.md"
out.write_text(s, encoding="utf-8")

# checks
print("ABSTRACT words:", abstract_wc, "(limit 250)")
print("MAIN TEXT words:", main_wc, "(limit 3000)")
hl = s.split("# Highlights", 1)[1].split("---", 1)[0]
for line in [l.strip() for l in hl.strip().splitlines() if l.strip().startswith("- ")]:
    body = line[2:].strip()
    print(f"HIGHLIGHT len={len(body):3d} :: {body}")
print("placeholders left:", sorted(set(re.findall(r"\[\[[^\]]*\]\]", s))))
print("leftover braces:", re.findall(r"\{\{[^}]*\}\}", s))
