import sys, glob, os
from pypdf import PdfReader
for f in sorted(glob.glob("papers/*.pdf")):
    try:
        r = PdfReader(f); t = (r.pages[0].extract_text() or "")[:90].replace("\n"," ")
        print(f"{os.path.basename(f)[:45]:45s} {os.path.getsize(f)//1024:6d}KB p={len(r.pages):3d} | {t}")
    except Exception as e: print(f, "ERR", e)
