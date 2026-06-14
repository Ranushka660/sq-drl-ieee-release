#!/usr/bin/env python3
"""Generates a 2-page summarised LESP chapter Word document."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUTPUT = r'D:\IIT\Final Project\Documents\LESP_Chapter4_Corrected.docx'

doc = Document()

# ── Page setup: 1 inch margins all sides, A4 ─────────────────────────────────
for section in doc.sections:
    section.top_margin    = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin   = Inches(1)
    section.right_margin  = Inches(1)
    section.page_height   = Pt(841.9 * 20 / 20)   # A4
    section.page_width    = Pt(595.3 * 20 / 20)

# ── Style helpers ─────────────────────────────────────────────────────────────
def chapter_heading(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after  = Pt(6)
    run = p.add_run(text.upper())
    run.bold = True
    run.font.name = 'Times New Roman'
    run.font.size = Pt(16)
    return p

def section_heading(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after  = Pt(3)
    run = p.add_run(text)
    run.bold = True
    run.font.name = 'Times New Roman'
    run.font.size = Pt(14)
    return p

def body_para(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after  = Pt(3)
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    return p

def bullet_para(doc, label, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after  = Pt(3)
    p.paragraph_format.left_indent  = Inches(0.3)
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run_label = p.add_run(u'•  ' + label + ': ')
    run_label.bold = True
    run_label.font.name = 'Times New Roman'
    run_label.font.size = Pt(12)
    run_body = p.add_run(text)
    run_body.font.name = 'Times New Roman'
    run_body.font.size = Pt(12)
    return p

# ── Content ───────────────────────────────────────────────────────────────────

chapter_heading(doc, 'Chapter 4 – Legal, Ethical, Social and Professional Issues (LESP)')

section_heading(doc, '4.1 Chapter Overview')
body_para(doc,
    'Deploying a DRL-based control system in a cyber-physical microgrid environment comes with '
    'responsibilities that extend beyond technical performance. Because SQ-DRL autonomously '
    'governs energy dispatch, interfaces with lithium-ion hardware, and directly affects '
    'operational cost, it must satisfy regulatory, ethical, and professional obligations. '
    'This chapter examines the legal, ethical, social, and professional (LESP) dimensions '
    'of the research with reference to the BCS Code of Conduct, GDPR, and AI safety principles.')

section_heading(doc, '4.2 BCS Code of Conduct')
body_para(doc,
    'All research, development, and evaluation adhered strictly to the BCS Code of Conduct '
    '(BCS, 2022).')
bullet_para(doc, 'Public Interest and Safety',
    'The deterministic Hard Physics Clamp (5–95% SoC) ensures the AI cannot force '
    'lithium-ion hardware into dangerous operational conditions, favouring long-term '
    'environmental sustainability over short-term economic gain.')
bullet_para(doc, 'Professional Competence and Integrity',
    'Rigorously tested open-source libraries (PyTorch, Stable-Baselines3, ONNX) were selected '
    'over unproven custom architectures. INT8 quantization and Raspberry Pi edge deployment '
    'represented deliberate and documented skill development.')

section_heading(doc, '4.3 Social Issues')
bullet_para(doc, 'Accessibility',
    'INT8 quantization enables advanced energy management on low-cost edge hardware, '
    'removing the dependency on expensive cloud infrastructure and broadening access.')
bullet_para(doc, 'Societal Impact',
    'Autonomous solar-aware load balancing reduces overload on the national grid and '
    'decreases dependence on fossil-powered peaker plants, supporting climate mitigation.')
bullet_para(doc, 'Dataset Bias',
    'To counter geographic bias from the NREL 2020 solar dataset, the framework supports '
    'localised meteorological fine-tuning prior to real-world deployment.')

section_heading(doc, '4.4 Legal Issues')
bullet_para(doc, 'GDPR Compliance',
    'The system processes only environmental sensor readings, CEB tariff tiers, and battery '
    'state data — no Personally Identifiable Information — making it inherently '
    'GDPR-compliant by design.')
bullet_para(doc, 'Intellectual Property and Consent',
    'All third-party tools (OpenAI Gymnasium, PyTorch, ONNX) are used under their respective '
    'open-source licences. Training data sourced exclusively from public NREL and CEB datasets '
    'required no private data handling or user consent.')

section_heading(doc, '4.5 Ethical Issues')
bullet_para(doc, 'Hardware Accountability',
    'The hard physics clamp prevents the AI from sacrificing battery longevity for short-term '
    'cost gains, reducing the risk of premature e-waste from unsafe battery cycling.')
bullet_para(doc, 'Transparency',
    'Safety override decisions are logged alongside neural network outputs, providing a '
    'deterministic audit trail that mitigates the black-box opacity of deep learning.')
bullet_para(doc, 'Data Anonymisation',
    'All load data is processed as localised, instantaneous values. No historical household '
    'consumption data is transmitted to any centralised system, preserving occupant privacy.')

section_heading(doc, '4.6 Professional Issues')
bullet_para(doc, 'Integrity of Reporting',
    'Suboptimal baseline results are reported transparently — including the DQN agent\'s '
    'higher operational cost and the 33 SoC violations of the unshielded PPO — rather '
    'than tuning baselines to inflate the proposed framework\'s advantage.')
bullet_para(doc, 'Responsible Disclosure',
    'The model executes locally via HIL deployment rather than through an exposed cloud API, '
    'minimising the cyber-attack surface of the edge IoT system.')

section_heading(doc, '4.7 Chapter Summary')
body_para(doc,
    'The SQ-DRL framework addresses the LESP landscape through its core architecture: data '
    'minimisation ensures GDPR compliance, INT8 quantization democratises access to edge AI, '
    'and deterministic safety clamps prevent unsafe battery cycling and associated e-waste. '
    'Together, these properties establish the legal, ethical, and professional foundation '
    'required for deploying autonomous reinforcement learning in cyber-physical energy systems.')

doc.save(OUTPUT)
print('Saved:', OUTPUT)
