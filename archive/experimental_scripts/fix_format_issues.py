# -*- coding: utf-8 -*-
"""
Fix actionable formatting issues from format.txt review.
Targets: IEEE-Access-Journal-Revised.docx
Issues fixed:
  #2  Duplicate figure caption numbering (remove "Fig. X." prefix from captions)
  #3  Footer "VOLUME 01, 2026" — clear to IEEE template default
  #7  Overly long figure captions — trim results/interpretation to body text
  #8  Raw GitHub URL in body paragraph — replace with formal reference text
Issues requiring manual Word editing (noted, not automated):
  #1  Subsection numbering (disable Word auto-multilevel list)
  #4  Equation formatting (convert ASCII to OMML in Word)
  #6  Table cell overflow (adjust column widths in Word)
  #9  All-caps subsection titles (Title Case — check in Word)
  #10 Dense paragraph formatting (split paragraphs in Word)
  #11 Inconsistent dash formatting (already partially fixed)
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import re
from docx import Document
from docx.oxml.ns import qn

INPUT  = 'IEEE-Access-Journal-Revised.docx'
OUTPUT = 'IEEE-Access-Journal-Revised.docx'

doc = Document(INPUT)
paras = doc.paragraphs


def para_text(p):
    return ''.join(r.text for r in p.runs)


def set_para_text(para, new_text):
    if not para.runs:
        para.add_run(new_text)
        return
    para.runs[0].text = new_text
    for r in para.runs[1:]:
        r.text = ''


def replace_in_para(para, old, new):
    full = para_text(para)
    if old in full:
        set_para_text(para, full.replace(old, new))
        return True
    return False


def replace_everywhere(old, new):
    n = 0
    for p in doc.paragraphs:
        if replace_in_para(p, old, new):
            n += 1
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    if replace_in_para(p, old, new):
                        n += 1
    return n


# ===========================================================
# ISSUE #2 — Remove "Fig. X." prefix from all Fig Caption paragraphs
# Word's "Fig Caption" style or FIGURE heading auto-generates "FIGURE N."
# Having "Fig. X." inside the caption text creates "FIGURE 1. Fig. 1. text"
# ===========================================================
print("=== ISSUE #2: Remove Fig. X. prefix from captions ===")

# Concise, correctly prefixed captions (without "Fig. N." at start)
caption_map = {
    62: 'SQ-DRL runtime inference architecture. State data from the microgrid environment flows to the Edge Controller (Raspberry Pi 4), where the Quantized PPO Policy (INT8) generates a raw action validated by the Safety Shield Check before being applied as a safe control signal.',
    104: 'Total grid cost comparison across SQ-DRL, Rule-Based, and DQN agents over the primary 72-hour evaluation window.',
    106: 'Cumulative grid cost over the primary 72-hour evaluation window. The green shaded area represents the cumulative cost saving of SQ-DRL relative to DQN.',
    111: 'Battery SoC comparison across all three agents over the primary 72-hour window. Left: SQ-DRL (safe, zero violations). Centre: DQN baseline (passive). Right: Unsafe PPO ablation (battery damage zones shown in red).',
    113: 'SQ-DRL (Safe PPO) 72-hour load-balancing timeline. Background shading indicates CEB tariff periods; red dashed bounds indicate the SoC safety envelope [0.05, 0.95].',
    115: 'DQN baseline 72-hour load-balancing timeline.',
    119: 'Action distribution comparison: SQ-DRL vs. DQN baseline over the primary 72-hour evaluation window.',
    126: 'SoC trajectory of the Unsafe PPO ablation agent (PPO without hard constraints). Pink regions indicate battery damage zones (SoC < 0.05 or SoC > 0.95).',
}

for idx, new_caption in caption_map.items():
    p = paras[idx]
    old_text = para_text(p)
    if old_text.startswith('Fig.'):
        set_para_text(p, new_caption)
        print(f"  [{idx}] Updated: {new_caption[:70]}...")
    else:
        print(f"  [{idx}] WARNING — did not start with 'Fig.': {old_text[:60]}")

# Also catch any Fig Caption paragraphs not at the expected indices
for i, p in enumerate(doc.paragraphs):
    if i in caption_map:
        continue
    if p.style.name == 'Fig Caption' and para_text(p).startswith('Fig.'):
        txt = para_text(p)
        # Strip "Fig. N. " prefix
        new_txt = re.sub(r'^Fig\.\s*\d+\.\s*', '', txt)
        if new_txt != txt:
            set_para_text(p, new_txt)
            print(f"  [{i}] Stripped Fig prefix (unexpected index): {new_txt[:70]}")


# ===========================================================
# ISSUE #3 — Footer: clear "VOLUME 01, 2026" from all sections
# IEEE Access submission uses default template footer (page number only
# or left blank); manual "VOLUME 01, 2026" is non-compliant.
# ===========================================================
print("\n=== ISSUE #3: Clear footer VOLUME 01, 2026 ===")
cleared = 0
for sect in doc.sections:
    for fp in sect.footer.paragraphs:
        txt = fp.text
        if 'VOLUME' in txt or '2026' in txt:
            set_para_text(fp, '')
            cleared += 1
            print(f"  Cleared footer para: {repr(txt)}")
if cleared == 0:
    print("  No matching footer paragraphs found (may already be cleared)")
else:
    print(f"  {cleared} footer paragraph(s) cleared")


# ===========================================================
# ISSUE #7 — Long figure captions already handled above in caption_map.
# These metrics should remain in the Results section body text only.
# Figures 5, 6, 7, 8 previously contained: "Total grid cost: Rs. X |
# SoC violations: Y | Shield activations: Z" — removed above.
# ===========================================================
print("\n=== ISSUE #7: Long captions handled in caption_map above ===")
long_cap_markers = [
    'Total grid cost: Rs.',
    'SoC violations:',
    'Shield activations:',
    'violation rate)',
    '21.5% higher cost',
]
remaining = []
for i, p in enumerate(doc.paragraphs):
    for marker in long_cap_markers:
        if marker in p.text and p.style.name == 'Fig Caption':
            remaining.append((i, p.text[:80]))
if remaining:
    print(f"  WARNING — result metrics still in captions: {remaining}")
else:
    print("  PASS — no result metrics found in Fig Caption paragraphs")


# ===========================================================
# ISSUE #8 — Raw GitHub URL in body text (para [83])
# Format reviewer: "Raw URLs interrupt visual flow and appear unpolished."
# Replace the inline URL with formal reference to Data Availability Statement.
# The URL itself is kept in the Data Availability Statement (para [158]).
# ===========================================================
print("\n=== ISSUE #8: Replace raw GitHub URL in body text ===")
old_url_sentence = (
    'Training convergence curves showing cumulative reward over 250,000 timesteps '
    'are available in the project repository (https://github.com/Ranu660/sq-drl-microgrid).'
)
new_url_sentence = (
    'Training convergence curves showing cumulative reward over 250,000 timesteps '
    'are available in the project repository (see Data Availability Statement).'
)
n = replace_everywhere(old_url_sentence, new_url_sentence)
if n:
    print(f"  Fixed: {n} replacement(s)")
else:
    # Try a shorter anchor
    old_short = 'https://github.com/Ranu660/sq-drl-microgrid'
    # Only replace if it appears in a body paragraph (not Data Availability / References)
    for i, p in enumerate(doc.paragraphs):
        if old_short in p.text and i not in (158, 159, 160, 179, 180):
            txt = para_text(p)
            # Replace the URL inline reference
            new_txt = txt.replace(
                f'(https://github.com/Ranu660/sq-drl-microgrid)',
                '(see Data Availability Statement)'
            )
            if new_txt != txt:
                set_para_text(p, new_txt)
                print(f"  [{i}] Replaced inline GitHub URL")
            else:
                print(f"  [{i}] URL found but pattern not matched; text: {txt[txt.find('http')-20:txt.find('http')+60]}")


# ===========================================================
# SAVE
# ===========================================================
doc.save(OUTPUT)
print(f"\nSaved: {OUTPUT}")

# ---- Verification ----
doc2 = Document(OUTPUT)
checks = {
    'No Fig. prefix in Fig Caption paras': all(
        not para_text(p).startswith('Fig.')
        for p in doc2.paragraphs if p.style.name == 'Fig Caption'
    ),
    'Footer VOLUME cleared': all(
        'VOLUME' not in p.text and '2026' not in p.text
        for sect in doc2.sections for p in sect.footer.paragraphs
    ),
    'No raw GitHub URL in body': not any(
        'github.com/Ranu660' in p.text
        for i, p in enumerate(doc2.paragraphs) if i < 155
    ),
    'Data Availability Statement URL preserved': any(
        'github' in p.text.lower()
        for p in doc2.paragraphs[150:]
    ),
    'No result metrics in captions': all(
        'Total grid cost: Rs.' not in p.text
        for p in doc2.paragraphs if p.style.name == 'Fig Caption'
    ),
}
print("\n=== VERIFICATION ===")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}: {k}")
