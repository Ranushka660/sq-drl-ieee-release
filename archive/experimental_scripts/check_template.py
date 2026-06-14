from docx import Document
from docx.oxml.ns import qn

doc = Document('Access-Template-2024.docx')
for i, sec in enumerate(doc.sections):
    sp = sec._sectPr
    cols = sp.find(qn('w:cols'))
    if cols is not None:
        print(f'Section {i}: cols num={cols.get(qn("w:num"))}, space={cols.get(qn("w:space"))}, equalWidth={cols.get(qn("w:equalWidth"))}')
    else:
        print(f'Section {i}: no cols element (single column)')
    print(f'  page: w={sec.page_width.inches:.2f}" h={sec.page_height.inches:.2f}"')
    print(f'  margins: L={sec.left_margin.inches:.2f}" R={sec.right_margin.inches:.2f}" T={sec.top_margin.inches:.2f}" B={sec.bottom_margin.inches:.2f}"')
