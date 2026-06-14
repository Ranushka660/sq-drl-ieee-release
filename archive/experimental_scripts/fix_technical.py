# -*- coding: utf-8 -*-
"""
Technical accuracy fix for IEEE-Access-Journal-Revised.docx.
Cross-checked against: results/eval_all_agents_summary.csv,
                       results/fp32_vs_int8.csv,
                       results/efficiency_sensitivity.csv,
                       results/pi_latency_benchmark.csv
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
from docx.oxml.ns import qn

INPUT  = 'IEEE-Access-Journal-Revised.docx'
OUTPUT = 'IEEE-Access-Journal-Revised.docx'

doc   = Document(INPUT)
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
        if replace_in_para(p, old, new): n += 1
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    if replace_in_para(p, old, new): n += 1
    return n

def set_cell(tbl, row, col, text):
    cell = tbl.rows[row].cells[col]
    for p in cell.paragraphs:
        set_para_text(p, '')
    cell.paragraphs[0].add_run(text)

# ===========================================================
# FIX T1 — "17.7%" → "21.5%" in all prose
# Root cause: paper computed (soft-sqdrl)/soft = 17.7% (wrong base)
# Correct formula: (soft-sqdrl)/sqdrl = 21.5% ("X% higher cost")
# Actual values: (1791.04 - 1474.13) / 1474.13 * 100 = 21.50%
# ===========================================================
n = replace_everywhere('17.7% higher cost', '21.5% higher cost')
n += replace_everywhere('17.7% costlier than SQ-DRL', '21.5% costlier than SQ-DRL')
n += replace_everywhere('17.7% above SQ-DRL', '21.5% above SQ-DRL')
n += replace_everywhere('17.7% versus a soft-constrained PPO ablation',
                         '21.5% versus a soft-constrained PPO ablation')
n += replace_everywhere('and 17.7% higher cost', 'and 21.5% higher cost')
n += replace_everywhere('achieves 17.7%', 'achieves 21.5%')
print(f"Fix T1 (17.7% -> 21.5%): {n} replacements")
# Verify no 17.7% remains
remain = [i for i, p in enumerate(paras) if '17.7%' in p.text]
print(f"  Remaining 17.7% occurrences: {remain}")


# ===========================================================
# FIX T2 — Table II (PPO Hyperparameters): "Random seed | 42"
# The training used five seeds {0,7,21,42,99}; best seed=99 deployed
# ===========================================================
# Table 1 = hyperparameter table (TABLE II in the paper, index 1 in docx tables)
hyper_tbl = doc.tables[1]
# Find the "Random seed" row
for r_idx, row in enumerate(hyper_tbl.rows):
    if 'Random seed' in row.cells[0].text or 'Random seed' in row.cells[0].text:
        if row.cells[1].text.strip() == '42':
            set_cell(hyper_tbl, r_idx, 1, '99 (best of {0,7,21,42,99})')
            set_cell(hyper_tbl, r_idx, 2, 'Best seed selected by lowest mean evaluation cost')
            print(f"Fix T2 (Table II Random seed): updated row {r_idx}")
            break
else:
    # Manual check
    for r_idx, row in enumerate(hyper_tbl.rows):
        print(f"  Table II row {r_idx}: {[c.text[:30] for c in row.cells]}")


# ===========================================================
# FIX T3 — Para [149]: wrong cross-reference "Section VI-E"
# VI-E = Edge Deployment; efficiency analysis results are in VII-C
# ===========================================================
p149 = paras[149]
if 'Section VI-E' in p149.text:
    replace_in_para(p149, 'Section VI-E', 'Section VII-C')
    print("Fix T3 (para [149] Section VI-E -> VII-C): fixed")
else:
    # Search all paragraphs
    for i, p in enumerate(paras):
        if 'efficiency sensitivity analysis (Section VI-E)' in p.text:
            replace_in_para(p, 'efficiency sensitivity analysis (Section VI-E)',
                              'efficiency sensitivity analysis (Section VII-C)')
            print(f"Fix T3 (Section VI-E cross-ref at [{i}]): fixed")
            break
    else:
        print("Fix T3: pattern not found, searching broader...")
        for i, p in enumerate(paras):
            if 'Section VI-E' in p.text and 'efficiency' in p.text.lower():
                replace_in_para(p, 'Section VI-E', 'Section VII-C')
                print(f"Fix T3 at [{i}]: fixed")


# ===========================================================
# FIX T4 — Para [29]: garbled sentence after HIL replacement
# "edge is mandated by grid interconnection standards"
# After replace_everywhere("Hardware-in-the-Loop", "edge-inference-in-the-loop"),
# the sentence became malformed.
# ===========================================================
p29 = paras[29]
garbled = 'edge is mandated by grid interconnection standards'
correct = 'Edge-inference-in-the-loop validation is mandated by grid interconnection standards'
if garbled in p29.text:
    replace_in_para(p29, garbled, correct)
    print("Fix T4 (para [29] garbled sentence): fixed")
else:
    # broader search
    for i, p in enumerate(paras):
        if 'edge is mandated' in p.text:
            replace_in_para(p, 'edge is mandated', 'Edge validation is mandated')
            print(f"Fix T4 (garbled at [{i}]): fixed")
            break
    else:
        print(f"Fix T4: garbled sentence not found. Para [29]: {repr(p29.text[:100])}")


# ===========================================================
# FIX T5 — Table I Row 5: "Edge DRL [8]" cost reduction
# The values "10.0%/47.2%" are OUR SQ-DRL results, not Jang et al.'s.
# [8] = Jang et al. (knowledge transfer for embedded DRL, IoT 2020)
# does not report energy management cost reductions vs rule-based/DQN.
# ===========================================================
state_of_art_tbl = doc.tables[0]  # Table I is first table
for r_idx, row in enumerate(state_of_art_tbl.rows):
    if '[8]' in row.cells[0].text and 'Edge DRL' in row.cells[0].text:
        # Fix cost reduction column (col 1)
        if row.cells[1].text.strip() == '10.0%/47.2%':
            set_cell(state_of_art_tbl, r_idx, 1, 'N/A†')
            set_cell(state_of_art_tbl, r_idx, 5, 'Yes (INT8)')
            print(f"Fix T5 (Table I Row {r_idx} Edge DRL [8] cost): fixed to N/A†")
        break
else:
    print("Fix T5: Edge DRL [8] row not found in Table I")
    for r_idx, row in enumerate(state_of_art_tbl.rows):
        print(f"  Row {r_idx}: {[c.text[:25] for c in row.cells]}")


# ===========================================================
# FIX T6 — Table I footnote: add † explanation for Edge DRL [8]
# The table's last row or footnote row should mention N/A†
# ===========================================================
# Find footnote paragraph (after table, marked with *)
# Look for the existing footnote para after the table
for i, p in enumerate(paras):
    if p.text.strip().startswith('* Indicative literature range'):
        # Add a second footnote sentence
        full = p.text
        if '†' not in full:
            set_para_text(p, full + ' † Jang et al. [8] reports embedded DRL for a different task domain; cost reduction relative to rule-based/DQN EMS baselines is not reported in that work.')
            print(f"Fix T6 (Table I footnote): added † explanation at [{i}]")
        break
else:
    print("Fix T6: footnote paragraph not found")


# ===========================================================
# FIX T7 — Abstract: "constraint violations" is imprecise for Soft-PPO
# Soft-PPO has 0 actual violations (evaluated with shield); the 2.12x
# refers to shield FIRES (boundary-adjacent actions), not violations.
# Change: "2.12x more constraint violations" -> "2.12x more shield activations"
# ===========================================================
n = replace_everywhere('2.12× more constraint violations',
                        '2.12× more safety-shield activations')
n += replace_everywhere('2.12x more constraint violations',
                        '2.12x more safety-shield activations')
print(f"Fix T7 (constraint violations -> shield activations): {n}")


# ===========================================================
# FIX T8 — Table III / para [108]: add std to rule-based shield fires
# Current: "10.00" with no uncertainty. Rule-based is deterministic
# across seeds but may vary across windows. Flag with note.
# ===========================================================
# Find Table III (table index 2)
perf_tbl = doc.tables[2]
for r_idx, row in enumerate(perf_tbl.rows):
    row_texts = [c.text.strip() for c in row.cells]
    if 'Shield Fires' in row_texts[0]:
        rule_based_col = row_texts[1] if len(row_texts) > 1 else ''
        print(f"Fix T8: Table III Shield Fires row: {row_texts}")
        # The rule-based column (col 2 in 4-col table or col 1 if labelled differently)
        # Check structure
        for c_idx, cell in enumerate(row.cells):
            if cell.text.strip() == '10.00':
                set_cell(perf_tbl, r_idx, c_idx, '10.0†')
                print(f"  Updated cell [{r_idx},{c_idx}] to '10.0†'")
        break


# ===========================================================
# FIX T9 — Verify and correct Table V (ablation) values
# From our CSV: SQ-DRL=1474.13, Soft-PPO=1791.04, DQN=2792.99
# Unsafe PPO (primary window 4200): 1064.08
# ===========================================================
ablation_tbl = doc.tables[4]
print("\nTable V (ablation) current values:")
for r_idx, row in enumerate(ablation_tbl.rows):
    print(f"  row {r_idx}: {[c.text[:40] for c in row.cells]}")
# The table shows +21.5% for Soft-PPO vs SQ-DRL (already correct from earlier fix)
# Just verify
for r_idx, row in enumerate(ablation_tbl.rows):
    for c in row.cells:
        if '17.7%' in c.text:
            # Replace any remaining 17.7% in ablation table
            for p in c.paragraphs:
                replace_in_para(p, '17.7%', '21.5%')
            print(f"  Fixed 17.7% in ablation table row {r_idx}")


# ===========================================================
# SAVE
# ===========================================================
doc.save(OUTPUT)
print(f"\nSaved: {OUTPUT}")

# ---- Verification ----
doc2 = Document(OUTPUT)
checks = {
    '17.7% removed from text': all('17.7%' not in p.text for p in doc2.paragraphs),
    '21.5% present in text':   any('21.5%' in p.text for p in doc2.paragraphs),
    'Section VII-C cross-ref': any('Section VII-C' in p.text for p in doc2.paragraphs),
    'No Section VI-E (efficiency)': not any(
        'efficiency sensitivity analysis (Section VI-E)' in p.text for p in doc2.paragraphs),
    'shield activations (not violations) in abstract': any(
        'shield activations' in p.text or 'shield-activations' in p.text
        for p in doc2.paragraphs[:5]),
    'Table II seed 99': any(
        '99 (best' in c.text
        for tbl in doc2.tables for row in tbl.rows for c in row.cells),
}
print("\n=== VERIFICATION ===")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}: {k}")
