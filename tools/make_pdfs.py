# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""PDF versions of the public Markdown documents, in docs/pdf/.

Needs pandoc (for example `pip install pypandoc_binary`) and LuaLaTeX (TeX Live with luaotfload,
fontspec and fvextra, and the DejaVu fonts with DejaVu Math TeX Gyre).  Run from anywhere:
    python tools/make_pdfs.py [FILE.md ...]
Without arguments it converts DOCUMENTS.  Links between the documents (`*.md`) point to the PDFs.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs"/"pdf"
DOCUMENTS = ["README.md", "docs/manual/tutorial.md", "docs/manual/user_manual.md", "docs/manual/options.md",
             "docs/technical_notes.md"]

# .md links -> .pdf links (all PDFs sit in docs/pdf/, so only the file name is kept)
LUA_FILTER = r"""
function Link(el)
  local t = el.target
  if not t:match("^%a+://") then
    local file, anchor = t:match("^([^#]*%.md)(#?.*)$")
    if file then
      el.target = file:match("([^/]+)%.md$") .. ".pdf" .. anchor
    end
  end
  return el
end

-- tables wider than the page: every column at least as wide as its longest word, the rest of
-- the width shared in proportion to the remaining length of its longest cell
function Table(tbl)
  local n = #tbl.colspecs
  local len, word = {}, {}
  for i = 1, n do len[i] = 1; word[i] = 1 end
  local function scan(rows)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        if i <= n then
          local text = pandoc.utils.stringify(cell.contents)
          len[i] = math.max(len[i], utf8.len(text) or #text)
          for w in text:gmatch("%S+") do word[i] = math.max(word[i], utf8.len(w) or #w) end
        end
      end
    end
  end
  scan(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do scan(body.body) end
  local total, words, extra = 0, 0, 0
  for i = 1, n do total = total + len[i]; words = words + word[i] + 2; extra = extra + len[i] - word[i] end
  if total < 90 then return nil end
  local page = math.max(95, words)
  local f = extra > 0 and math.max(0, page - words)/extra or 0
  local w = {}
  local sum = 0
  for i = 1, n do w[i] = word[i] + 2 + f*(len[i] - word[i]); sum = sum + w[i] end
  for i = 1, n do tbl.colspecs[i] = {tbl.colspecs[i][1], 0.98*w[i]/sum} end
  return tbl
end
"""

HEADER = r"""
\usepackage{fvextra}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,breakanywhere,commandchars=\\\{\}}
\fvset{breaklines,breakanywhere}
"""


def pandoc():
    exe = shutil.which("pandoc")
    if exe:
        return exe
    try:
        import pypandoc
        return pypandoc.get_pandoc_path()
    except (ImportError, OSError):
        raise SystemExit("pandoc not found: install it, or `pip install pypandoc_binary`")


def convert(md, exe, tmp):
    md = (ROOT/md).resolve()
    pdf = OUT/(md.stem + ".pdf")
    cmd = [exe, str(md), "-o", str(pdf), "--from", "gfm+tex_math_dollars", "--pdf-engine=lualatex",
           "--resource-path", str(md.parent), "--lua-filter", str(tmp/"links.lua"),
           "--include-in-header", str(tmp/"header.tex"),
           "-V", "mainfont=DejaVu Serif", "-V", "sansfont=DejaVu Sans",
           "-V", "mathfont=DejaVu Math TeX Gyre", "-V", "monofont=DejaVu Sans Mono", "-V", "monofontoptions=Scale=0.85",
           "-V", "fontsize=10pt", "-V", "geometry:margin=2.2cm", "-V", "colorlinks=true",
           "-V", "linkcolor=blue", "-V", "urlcolor=blue"]
    subprocess.run(cmd, check=True, cwd=md.parent)
    print(f"{md.relative_to(ROOT)} -> {pdf.relative_to(ROOT)}")


def main(argv):
    exe = pandoc()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp/"links.lua").write_text(LUA_FILTER)
        (tmp/"header.tex").write_text(HEADER)
        for md in argv or DOCUMENTS:
            convert(md, exe, tmp)


if __name__ == "__main__":
    main(sys.argv[1:])
