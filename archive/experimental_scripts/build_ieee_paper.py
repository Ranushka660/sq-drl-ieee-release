#!/usr/bin/env python3
"""
IEEE Access Paper Generator -- SQ-DRL (using official Access-Template-2024.docx)
Run:  python build_ieee_paper.py

Round-2 fixes applied (on top of Round-1):
  C1:  Abstract trimmed to ~235 words (was ~275)
  C2:  References reduced from 28 to 23: removed predatory [Agupugo], incomplete
       [Zhu CSEE], unindexed [Ashajyothi], out-of-context [Hao cyber], orphaned [Haarnoja]
  R1:  Vetter [23] added to thermal overcharge cite in III-D
  R3:  Convergence curves note added in V-B pointing to repository
  R4:  ONNX ARM claim softened in II-D (removed "superior throughput" assertion)
  R6:  Shield function renamed pi_safe -> sigma_safe in Eq. 8
  R7:  Action distribution %: body + caption now consistently 15/22/63 (sums to 100)
  R8:  SB3 model constructor seed (PPO(..., seed=42)) added in V-B
  R9:  Wilcoxon p and Cohen d rows removed from Table III (already in body text)
  R10: Gap-3 and II-E simulation cites [11],[12] -> [3] (Cao review)
       All in-text citations renumbered to match 23-ref list
"""
import os, sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Access-Template-2024.docx')
OUTPUT   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'IEEE_Access_SQ_DRL_final.docx')
_r       = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

IMG_COST_BAR  = os.path.join(_r, 'fig6_5_cost_bar.png')
IMG_CUMCOST   = os.path.join(_r, 'fig6_6_cumulative_cost.png')
IMG_SOC_CMP   = os.path.join(_r, 'fig6_4_soc_comparison.png')
IMG_SQDRL_TL  = os.path.join(_r, 'fig6_1_safe_ppo_72h.png')
IMG_DQN_TL    = os.path.join(_r, 'fig6_2_dqn_72h.png')
IMG_ACTDIST   = os.path.join(_r, 'fig6_7_action_dist.png')
IMG_ABLATION  = os.path.join(_r, 'fig6_3_unsafe_ppo_ablation.png')
IMG_BLOCKDIAG = os.path.join(_r, 'block-diagram.jpg')

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def styled(doc, text, style, bold=False, italic=False, size=None,
           align=None, sb=None, sa=None):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if sb is not None:
        p.paragraph_format.space_before = Pt(sb)
    if sa is not None:
        p.paragraph_format.space_after = Pt(sa)
    run = p.add_run(text)
    if bold:   run.bold   = bold
    if italic: run.italic = italic
    if size:   run.font.size = Pt(size)
    return p

def h1(doc, text):
    return styled(doc, text, 'H1')

def h2(doc, text):
    return styled(doc, text, 'H2_After H1')

def body(doc, text, indent=True):
    style = 'PARA_Indent' if indent else 'PARA'
    return styled(doc, text, style)

def eq_line(doc, text, num):
    p = doc.add_paragraph(style='Equation')
    pPr = p._p.get_or_add_pPr()
    tabs = OxmlElement('w:tabs')
    tab  = OxmlElement('w:tab')
    tab.set(qn('w:val'), 'right')
    tab.set(qn('w:pos'), '4464')
    tabs.append(tab)
    pPr.append(tabs)
    run = p.add_run('    ' + text + '\t(' + str(num) + ')')
    run.italic = True
    return p

def fig_caption(doc, text):
    return styled(doc, text, 'Fig Caption',
                  align=WD_ALIGN_PARAGRAPH.CENTER, sb=2, sa=6)

def table_caption(doc, text):
    return styled(doc, text, 'Table Caption',
                  align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=2)

def fig_insert(doc, img_path, n, caption, width=3.1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after  = Pt(1)
    run = p.add_run()
    run.add_picture(img_path, width=Inches(width))
    fig_caption(doc, 'Fig. ' + str(n) + '. ' + caption)

def _add_tbl_borders(tbl):
    tbl_xml = tbl._tbl
    tblPr = tbl_xml.find(qn('w:tblPr'))
    if tblPr is None:
        tblPr = OxmlElement('w:tblPr')
        tbl_xml.insert(0, tblPr)
    tblBorders = OxmlElement('w:tblBorders')
    for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        b = OxmlElement('w:' + edge)
        b.set(qn('w:val'), 'single')
        b.set(qn('w:sz'), '4')
        b.set(qn('w:space'), '0')
        b.set(qn('w:color'), '000000')
        tblBorders.append(b)
    tblPr.append(tblBorders)

def add_table(doc, headers, rows, fontsize=8):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = 'Normal Table'
    _add_tbl_borders(tbl)
    hdr = tbl.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        r = hdr[i].paragraphs[0].runs[0]
        r.font.name = 'Times New Roman'
        r.font.size = Pt(fontsize)
        r.bold = True
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for ri, row in enumerate(rows):
        cells = tbl.rows[ri + 1].cells
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            r = cells[ci].paragraphs[0].runs[0]
            r.font.name = 'Times New Roman'
            r.font.size = Pt(fontsize)
            cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph().paragraph_format.space_after = Pt(3)

def set_cols(section, n):
    sp = section._sectPr
    for c in sp.findall(qn('w:cols')):
        sp.remove(c)
    el = OxmlElement('w:cols')
    el.set(qn('w:num'), str(n))
    if n == 2:
        el.set(qn('w:space'), '400')
    sp.append(el)

def new_section(doc, cols):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after  = Pt(0)
    pPr    = p._p.get_or_add_pPr()
    sectPr = OxmlElement('w:sectPr')
    typ    = OxmlElement('w:type')
    typ.set(qn('w:val'), 'continuous')
    sectPr.append(typ)
    colEl  = OxmlElement('w:cols')
    colEl.set(qn('w:num'), str(cols))
    if cols == 2:
        colEl.set(qn('w:space'), '400')
    sectPr.append(colEl)
    pPr.append(sectPr)

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build():
    doc = Document(TEMPLATE)

    body_el = doc.element.body
    for child in list(body_el):
        if child.tag != qn('w:sectPr'):
            body_el.remove(child)

    # Body-level sectPr = last section (Introduction onwards) = 2 columns
    sec0 = doc.sections[0]
    set_cols(sec0, 2)

    # =========================================================
    # TITLE BLOCK  (single column)
    # =========================================================
    styled(doc, 'SQ-DRL: Safe and Quantized Deep Reinforcement Learning for '
                'Real-Time Energy Management in Smart Microgrids on Edge Devices',
           'Paper Title', align=WD_ALIGN_PARAGRAPH.CENTER)

    styled(doc, 'K.A. Ranushka Kalhara', 'AU',
           align=WD_ALIGN_PARAGRAPH.CENTER)

    styled(doc,
           'Informatics Institute of Technology, Colombo 06, Sri Lanka\n'
           'University of Westminster, London, United Kingdom\n'
           'ranushkakalharaofficial@gmail.com',
           'PI_No Space', align=WD_ALIGN_PARAGRAPH.CENTER)

    # =========================================================
    # ABSTRACT  (~235 words)
    # =========================================================
    p_abs = doc.add_paragraph(style='Abstract')
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r1 = p_abs.add_run('Abstract')
    r1.bold = True
    p_abs.add_run(
        u'—The global transition toward distributed renewable energy imposes '
        'conflicting requirements on microgrid energy management systems (EMS): '
        'cost optimization, deterministic safety constraint enforcement, and real-time '
        'execution on resource-constrained embedded hardware. Existing Deep Reinforcement '
        'Learning (DRL) approaches rely on soft reward penalties that cannot provide '
        'deterministic safety guarantees, while validated deployment pathways to embedded '
        'ARM processors remain absent from the literature. This paper presents SQ-DRL -- '
        'Safe and Quantized Deep Reinforcement Learning -- comprising: (i) a two-tier '
        'deterministic safety architecture (pre-action shield plus post-physics hard clamp) '
        'guaranteeing zero battery State-of-Charge (SoC) violations as an architectural '
        'invariant independent of the learned policy; (ii) INT8 Post-Training Quantization '
        '(PTQ) via ONNX Runtime, reducing model size by 39.4% (41.1 to 24.9 KB) while '
        'preserving all safety guarantees; and (iii) full Hardware-in-the-Loop (HIL) '
        'validation on a Raspberry Pi 4 with real National Renewable Energy Laboratory '
        '(NREL) solar irradiance data and Ceylon Electricity Board (CEB) Time-of-Use '
        'tariffs. Evaluated across five seasonal 72-hour windows, SQ-DRL achieves a mean '
        'grid cost reduction of 23.30% versus a rule-based controller (Rs. 1,059.32 vs '
        'Rs. 1,381.19; 1 USD approx. Rs. 295) and 63.36% versus a DQN baseline '
        '(Rs. 2,891.20), with zero SoC violations. A one-sided Wilcoxon signed-rank test '
        'confirms significance (W=15, p=0.031; Cohen\'s d=3.35 vs rule-based, d=8.57 vs '
        'DQN). An ablation study quantifies the safety compliance premium at Rs. 216.00 '
        'per 72-hour window (16.9%). The quantized model achieves 0.1420 ms average '
        'inference latency on Raspberry Pi 4 (49.86 ms margin below the 50 ms real-time '
        'requirement), confirming edge deployment feasibility.'
    )

    p_idx = doc.add_paragraph(style='Abstract')
    p_idx.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    ri = p_idx.add_run('Index Terms')
    ri.bold = True; ri.italic = True
    p_idx.add_run(
        u'—Battery energy storage systems, deep reinforcement learning, edge AI '
        'deployment, energy management system, hardware-in-the-loop validation, INT8 '
        'quantization, proximal policy optimization, safe reinforcement learning, smart '
        'microgrids, time-of-use tariff optimization.'
    )

    # sectPr in this paragraph describes the section ENDING here (title area) = 1 col
    new_section(doc, 1)

    # =========================================================
    # I. INTRODUCTION
    # =========================================================
    h1(doc, 'I. INTRODUCTION')

    body(doc,
        'The global power sector is undergoing a structural transformation driven by the rapid '
        'proliferation of Distributed Energy Resources (DERs), including rooftop solar '
        'photovoltaic (PV) systems and Battery Energy Storage Systems (BESS). Unlike '
        'conventional centralized generators that provide large rotating inertia and inherent '
        'frequency regulation, inverter-coupled DERs introduce stochastic generation profiles '
        'that create acute imbalances between supply and demand at the distribution level [1]. '
        'Residential microgrids -- localized grids capable of operating either grid-connected '
        'or in islanded mode -- have emerged as a principal architectural response to this '
        'challenge, enabling local energy arbitrage while preserving the option of grid '
        'independence during utility outages [1]. Within this architecture, an intelligent '
        'Energy Management System (EMS) is essential: it must coordinate the dispatch of solar '
        'generation, BESS cycling, and grid import/export decisions on a sub-hour basis while '
        'simultaneously satisfying economic objectives and physical safety constraints.')

    body(doc,
        'Dynamic Time-of-Use (ToU) tariff structures -- in which the grid electricity price '
        'varies by an order of magnitude across the daily cycle -- create a temporal arbitrage '
        'opportunity that is critically dependent on the EMS strategy. Under the Ceylon '
        'Electricity Board (CEB) tariff structure applicable in this work, the peak tariff '
        '(Rs. 54/kWh; 1 USD approx. Rs. 295) is 4.15 times the off-peak tariff (Rs. 13/kWh), '
        'creating a substantial incentive to shift grid consumption from peak to off-peak hours '
        'by strategically pre-charging the BESS [2]. Rule-based threshold controllers -- the '
        'dominant industrial approach -- operate on fixed charge/discharge set points calibrated '
        'for average conditions and therefore cannot adapt to the stochastic variability of '
        'solar irradiance and load demand [13]. Model Predictive Control (MPC) achieves '
        'optimality under deterministic forecasts but requires accurate system models and incurs '
        'significant computational overhead that scales poorly to real-time embedded '
        'deployment [3].')

    body(doc,
        'Deep Reinforcement Learning (DRL) has emerged as a practical model-free alternative '
        'that addresses these limitations by learning optimal dispatch policies through '
        'interaction with the environment, without requiring an explicit system model [3]. '
        'DRL agents trained with on-policy gradient methods such as Proximal Policy '
        'Optimization (PPO) have demonstrated improved stability in non-stationary '
        'reward landscapes -- precisely the condition imposed by time-varying ToU tariff '
        'structures -- relative to value-based methods such as Deep Q-Networks (DQN) [14]. '
        'However, the transition from simulation-trained DRL policies to safe, deployable '
        'control systems in real microgrid infrastructure requires overcoming a trilemma of '
        'conflicting requirements: physical safety enforcement, computational efficiency, '
        'and real-time responsiveness on resource-constrained edge hardware. A critical '
        'review of the existing literature reveals three unresolved gaps that collectively '
        'prevent this transition.')

    body(doc,
        'Gap 1 -- Dependency on Soft Safety Constraints: The predominant approach to safety '
        'in DRL-based energy management encodes the battery SoC constraint as a penalty term '
        'in the reward function, thereby converting a hard inequality constraint into a soft '
        'optimization objective [4]. This approach is fundamentally probabilistic: the '
        'agent is encouraged to avoid violations but retains the freedom to accept safety '
        'penalties when the economic gradient of cost minimization is sufficiently strong. '
        'Garcia and Fernandez [11] identify constraint satisfaction as a fundamental open '
        'challenge in safe reinforcement learning, and empirical violations under adversarial '
        'conditions are regularly observed in the literature. In safety-critical power '
        'infrastructure, a probabilistic safety guarantee is insufficient -- a single '
        'deep-discharge event can cause irreversible electrochemical degradation in '
        'lithium-ion cells [9], [23].')

    body(doc,
        'Gap 2 -- Lack of Edge-Specific Model Compression: Microgrid EMS controllers must '
        'execute locally on edge hardware to ensure system resilience when network connectivity '
        'is unavailable -- a requirement particularly acute in rural and developing-world '
        'deployments [5]. Existing Edge AI research for power systems predominantly focuses on '
        'offloading computation to edge servers rather than executing the control policy '
        'directly on the embedded device [6], [7]. Standard DRL inference libraries '
        '(e.g., PyTorch) carry framework overhead incompatible with the flash storage and RAM '
        'constraints of embedded processors. Post-Training Quantization (PTQ) to INT8 '
        'precision has been thoroughly validated for computer vision inference [17], but its '
        'application to safety-critical DRL control policies for embedded microgrid control '
        'has not been reported in the reviewed literature [8].')

    body(doc,
        'Gap 3 -- Absence of Hardware-in-the-Loop Validation: The performance claims of '
        'DRL-based EMS frameworks are almost universally validated in software simulation '
        'environments [3]. These environments omit the physical realities of real '
        'embedded hardware deployment: communication latency of REST API calls, operating '
        'system process scheduling variability, and the computational throughput limitations '
        'of ARM processors. Consequently, inference latency claims derived from simulation '
        'are unreliable predictors of real-time performance, and no published framework '
        'in the reviewed literature provides empirical evidence that a safe, '
        'hard-constrained DRL agent can execute within millisecond-level control loops on '
        'physical embedded hardware.')

    body(doc,
        'This paper presents SQ-DRL (Safe and Quantized Deep Reinforcement Learning), a '
        'framework that closes all three gaps through three corresponding architectural '
        'contributions. First, a two-tier deterministic safety architecture -- comprising a '
        'pre-action safety shield and a post-physics hard clamp -- enforces the SoC constraint '
        '[0.05, 0.95] as a structural invariant that holds regardless of the learned policy '
        'and cannot be compromised by quantization, fine-tuning, or policy replacement. '
        'Second, INT8 PTQ via ONNX Runtime reduces the model footprint by 39.4% while '
        'preserving the deterministic safety guarantees. Third, end-to-end HIL validation '
        'on a Raspberry Pi 4 provides, to the best of the authors\' knowledge, an empirical '
        'latency and safety characterization of a quantized DRL policy on embedded ARM '
        'hardware in a microgrid control context -- a validation pathway absent from the '
        'reviewed literature.')

    body(doc,
        'The experimental evaluation across five seasonal 72-hour windows using real NREL '
        '2020 solar irradiance data and CEB ToU tariffs demonstrates a mean 23.30% grid cost '
        'reduction relative to an industrial rule-based threshold controller and a 63.36% '
        'reduction relative to a DQN baseline, with zero SoC violations across all windows. '
        'A one-sided Wilcoxon signed-rank test confirms these reductions are statistically '
        'significant (p=0.031, n=5). An ablation study on the primary window provides an '
        'empirical quantification of the safety compliance premium -- Rs. 216.00 per '
        '72-hour window (16.9%) -- establishing a concrete numerical instance of the '
        'theoretical CMDP constraint cost [12] for the microgrid energy management domain. '
        'The quantized model achieves 0.1420 ms average inference latency on the '
        'Raspberry Pi 4 (49.86 ms margin below the 50 ms real-time requirement).')

    body(doc,
        'The remainder of this paper is structured as follows: Section II reviews related '
        'work. Section III formulates the system model and MDP problem. Section IV '
        'describes the SQ-DRL framework. Section V details the experimental setup. '
        'Section VI presents results. Section VII discusses implications and limitations. '
        'Section VIII concludes.')

    # =========================================================
    # II. RELATED WORK
    # =========================================================
    h1(doc, 'II. RELATED WORK')

    h2(doc, 'A. Traditional Energy Management in Microgrids')
    body(doc,
        'Early microgrid EMS approaches relied on rule-based threshold controllers that '
        'dispatch the BESS based on simple SoC set points and tariff period indicators [13]. '
        'While computationally trivial and straightforward to commission, these controllers '
        'are fundamentally non-adaptive: the fixed set points are calibrated for average '
        'irradiance and load conditions and cannot respond to the day-to-day variability '
        'inherent in rooftop PV generation. Under atypical irradiance profiles -- such as '
        'extended overcast periods or unexpected load spikes -- rule-based controllers '
        'frequently miss profitable arbitrage windows, yielding typical cost reductions of '
        'only 10--20% relative to passive grid-following strategies [13].')

    body(doc,
        'Model Predictive Control (MPC) addresses the adaptability limitation by solving '
        'a constrained optimization problem at each control step using forecast solar generation '
        'and load demand over a rolling horizon. MPC provides formal optimality guarantees '
        'conditional on forecast accuracy and can naturally incorporate SoC inequality '
        'constraints as hard bounds in the optimization problem [3]. However, MPC requires an '
        'accurate forward model of the system dynamics that degrades under stochastic '
        'residential microgrid conditions. Furthermore, the computational cost of solving a '
        'quadratic or mixed-integer program at each control step scales poorly to embedded '
        'processors with limited arithmetic throughput [5].')

    h2(doc, 'B. Deep Reinforcement Learning for Microgrid EMS')
    body(doc,
        'The application of DRL to microgrid energy management has progressed through three '
        'generations of methods. Value-based methods -- predominantly DQN [14] -- were the '
        'first to demonstrate that a neural network could learn profitable energy dispatch '
        'policies through trial-and-error interaction with a simulated microgrid environment '
        '[3], [13]. DQN approximates the action-value function Q(s,a) using a deep neural '
        'network and selects actions greedily with respect to this estimate. While effective in '
        'stationary environments, the off-policy epsilon-greedy exploration of DQN exhibits '
        'well-documented convergence instability under the non-stationary reward distributions '
        'introduced by ToU tariff structures, frequently settling in passive strategies that '
        'avoid the battery altogether [1].')

    body(doc,
        'Actor-Critic architectures -- which maintain a separate policy network (actor) and '
        'value function (critic) -- overcome the discrete action bottleneck of DQN and exhibit '
        'improved stability in temporally structured reward landscapes. PPO [15] achieves '
        'training stability through a clipped surrogate objective that prevents excessively '
        'large policy updates, which is particularly important in the tariff-structured '
        'environment where a single large gradient step can collapse the learned arbitrage '
        'strategy. Review studies consistently identify PPO as the preferred on-policy gradient '
        'method for ToU-structured microgrid control [3], [22], a finding that motivates '
        'its selection in the SQ-DRL framework.')

    body(doc,
        'Multi-agent DRL frameworks have been proposed for community-scale energy sharing, '
        'where multiple prosumers coordinate battery dispatch decisions [3]. Distributionally '
        'robust optimization [21] addresses uncertainty from renewable variability but requires '
        'solving complex optimization problems at each control step, limiting applicability '
        'on embedded hardware. Recent work by Aldahmashi and Ma [2] demonstrates DRL-based '
        'residential EMS with real-time performance in software simulation but does not address '
        'embedded deployment. The present work focuses on the single-agent residential '
        'microgrid as the natural unit of deployment for an embedded controller.')

    h2(doc, 'C. Safe Reinforcement Learning for Physical Systems')
    body(doc,
        'The challenge of imposing hard constraints on learned DRL policies is formally '
        'captured by the Constrained Markov Decision Process (CMDP) framework of Altman [12], '
        'which augments the standard MDP reward maximization with one or more inequality '
        'constraints on expected cumulative cost. In the microgrid context, the CMDP constraint '
        'corresponds to the SoC bounds mandated by battery manufacturer specifications and grid '
        'interconnection standards such as IEEE 1547 [20]. The dominant practical approach -- '
        'reward shaping -- incorporates the constraint as an additive penalty in the scalar '
        'reward signal [4]. This approach preserves the standard unconstrained DRL '
        'training framework but converts a hard inequality constraint into a soft optimization '
        'objective, offering no formal guarantee of constraint satisfaction at runtime.')

    body(doc,
        'Lyapunov-based safety methods offer formal constraint certificates by constructing '
        'a Lyapunov function that decreases monotonically along safe trajectories [9]. While '
        'theoretically rigorous, these methods require solving a constrained quadratic program '
        '(QP) at each control step -- prohibitive for real-time execution on embedded ARM '
        'processors without dedicated numerical co-processors. The safety-layer paradigm of '
        'Dalal et al. [10] provides a computationally lighter alternative by approximating '
        'the safety constraint as a linear function and analytically solving the projection, '
        'though this approximation introduces conservatism for nonlinear systems. '
        'The shielding paradigm -- replacing unsafe policy outputs with safe override actions '
        'via a deterministic decision procedure -- has been applied in robotics but has '
        'received limited attention in power system control. Garcia and Fernandez [11] '
        'conclude that architectural enforcement is necessary for safety-critical applications '
        'where probabilistic guarantees are insufficient, affirming the theoretical motivation '
        'for the SQ-DRL two-tier architecture.')

    h2(doc, 'D. Edge AI and Model Compression for DRL')
    body(doc,
        'Post-Training Quantization (PTQ) reduces the numerical precision of learned weights '
        'from 32-bit floating-point (FP32) to 8-bit integer (INT8) representations, '
        'decreasing model size by approximately 4x and enabling arithmetic operations on '
        'integer units that execute more efficiently on ARM processors [17]. Jacob et al. [17] '
        'demonstrate that INT8 quantization of convolutional neural networks achieves '
        'negligible accuracy degradation (below 1% on ImageNet) relative to FP32 baselines. '
        'ONNX Runtime provides platform-specific inference kernels for ARM processors, '
        'enabling efficient deployment without the full PyTorch framework overhead. '
        'Jang et al. [8] demonstrate knowledge transfer for on-device DRL in '
        'resource-constrained embedded systems but neither enforce physical safety constraints '
        'nor consider their interaction with quantization. No published work in the reviewed '
        'literature applies PTQ to a safety-critical DRL control policy executing directly '
        'on an embedded processor for physical energy system management.')

    h2(doc, 'E. Hardware-in-the-Loop Validation for Power System Controllers')
    body(doc,
        'Hardware-in-the-Loop (HIL) testing is a mature validation methodology in power '
        'electronics, where physical control hardware is interfaced with a real-time '
        'simulation of the plant to validate controller behavior under realistic electrical '
        'dynamics. HIL is mandated by grid interconnection standards such as IEEE 1547 [20] '
        'for inverter certification and provides evidence that controller timing, interrupt '
        'latency, and numerical precision are adequate for safe grid operation. The '
        'overwhelming majority of DRL-based EMS studies validate performance exclusively in '
        'software simulation on high-performance workstations [3]. To the best of the '
        'authors\' knowledge, no published framework provides full end-to-end HIL validation '
        'of a quantized, hard-constrained DRL EMS policy executing on an embedded ARM '
        'processor at real-time control loop frequencies.')

    h2(doc, 'F. Positioning of This Work')
    body(doc,
        'Table I positions SQ-DRL against representative state-of-the-art approaches '
        'across five dimensions: cost reduction performance, hard safety guarantee, '
        'embedded edge deployment, HIL validation, and model compression. The defining '
        'characteristic of SQ-DRL is its simultaneous satisfaction of all five dimensions. '
        'Note that the cost reduction figures for existing approaches in Table I are '
        'indicative ranges derived from the reviewed literature and do not represent results '
        'from the cited papers evaluated on this specific dataset.')

    table_caption(doc, 'TABLE I\nComparison with State-of-the-Art Approaches')
    add_table(doc,
        ['Method', 'Cost Reduction', 'Hard Safety', 'Edge Deploy', 'HIL Valid.', 'Compressed'],
        [
            ['Rule-Based EMS [13]',       '10-20%*',   'Manual rules', 'Yes',        'No',  'N/A'],
            ['Standard DQN [14]',         '30-40%*',   'None',         'Limited',    'No',  'No'],
            ['Soft-Constraint PPO [4]',   '45-55%*',   'Soft penalty', 'No',         'No',  'No'],
            ['Lyapunov Safe RL [9]',      '~40-50%*',  'Formal (QP)',  'Server only','No',  'No'],
            ['Edge DRL [8]',              'N/A',        'None',         'On-device',  'No',  'Yes'],
            ['SQ-DRL (This work)',        '23.3%/63.4%','Guaranteed',  'Yes(0.14ms)','Yes', 'INT8'],
        ], fontsize=8)
    body(doc, '* Indicative literature range, not evaluated on this dataset.',
         indent=False)

    h2(doc, 'G. Evaluation Methodology and Benchmarking Gaps')
    body(doc,
        'A critical but under-discussed gap in the DRL-based EMS literature concerns the '
        'absence of standardised evaluation protocols and hardware-grounded benchmarking '
        'metrics. The overwhelming majority of studies report economic performance metrics '
        '-- cumulative reward or total operational cost -- as their primary measure, while '
        'physical safety metrics are either absent or reported only as a component of the '
        'penalised reward signal, making it impossible to determine the true rate of '
        'constraint violations [1]. Where explicit safety metrics are employed, they tend '
        'to be probabilistic -- e.g., average voltage deviation or violation probability -- '
        'rather than the maximum constraint violation and safety intervention count that '
        'deterministic safety evaluation requires [11].')

    body(doc,
        'A second systematic gap is the near-complete absence of computational performance '
        'metrics (inference latency, model file size) in the DRL-based power systems '
        'literature [3]. Training time is occasionally reported, but it reflects server-side '
        'learning and provides no guidance on edge deployment feasibility. Only a small '
        'number of Edge AI studies -- primarily in IoT contexts rather than power systems '
        '-- actively measure inference latency and model size [8]. The absence of these '
        'hardware-based metrics from the DRL-EMS body of work means that the majority '
        'of "smart grid AI" investigations remain theoretically validated but empirically '
        'unverified within the constraints of physical embedded processors. The present '
        'work addresses this gap by reporting inference latency, model file size, and '
        'safety violation count alongside cost reduction, providing a complete multi-'
        'dimensional evaluation profile as advocated by [22].')

    # =========================================================
    # III. SYSTEM MODEL AND PROBLEM FORMULATION
    # =========================================================
    h1(doc, 'III. SYSTEM MODEL AND PROBLEM FORMULATION')

    h2(doc, 'A. Microgrid Physical Architecture')
    body(doc,
        'The target system models a grid-connected residential microgrid comprising three '
        'principal components: a 5 kW peak rooftop PV generation system, a 10 kWh '
        'lithium-ion BESS with a maximum charge/discharge rate of 2 kW per control '
        'interval, and a household load with a peak demand of 5 kW. The microgrid '
        'connects to the Ceylon Electricity Board (CEB) utility grid, which provides a '
        'balancing supply/sink for net energy import or export. The EMS issues discrete '
        'energy dispatch decisions at hourly intervals, aligned with the temporal resolution '
        'of the NREL solar irradiance dataset and the CEB ToU tariff periods.')

    body(doc,
        'The CEB ToU tariff structure divides the 24-hour day into three pricing tiers: '
        'off-peak (22:00--06:00, Rs. 13/kWh), standard daytime (06:00--18:30, Rs. 25/kWh), '
        'and peak (18:30--22:00, Rs. 54/kWh). The peak-to-off-peak price ratio of 4.15x '
        'creates a strong economic incentive for energy arbitrage: charging the BESS during '
        'off-peak and discharging during peak hours can offset the majority of peak-hour '
        'grid imports. Exploiting this opportunity requires the EMS to correctly identify '
        'the current tariff tier, anticipate the SoC evolution over multiple future '
        'timesteps, and coordinate charging with periods of high solar generation -- a '
        'multi-dimensional decision problem well-suited to DRL.')

    h2(doc, 'B. Energy Balance and Battery Dynamics')
    body(doc,
        'At each hourly timestep t, the net power balance of the microgrid is governed by '
        'the energy conservation equation. Let P_solar,t denote the PV generation (kW), '
        'P_load,t the household consumption (kW), and P_batt,t the battery power using '
        'the standard generator convention (positive for discharge -- injection to bus; '
        'negative for charge -- consumption from bus). The net grid import per control '
        'interval (delta_t = 1 hour) is:')
    eq_line(doc, 'E_grid,t = max(0, P_load,t - P_solar,t - P_batt,t)', 1)

    body(doc,
        'where E_grid,t >= 0 is the energy purchased from the grid (kWh). When the battery '
        'discharges (P_batt,t > 0) it injects power to the bus, reducing grid import; '
        'when charging (P_batt,t < 0) it consumes power from the bus, increasing grid '
        'import. This work adopts a simplified linear battery model with capacity '
        'C_batt = 10 kWh. Charging and discharging efficiency losses, self-discharge, and '
        'temperature-dependent capacity variation are omitted from this initial framework '
        'validation -- an acknowledged simplification addressed in Section VII-D. The SoC '
        'update is:')
    eq_line(doc, 'SoC_{t+1} = SoC_t - P_batt,t * delta_t / C_batt', 2)
    body(doc,
        'where delta_t = 1 hour is the control timestep and P_batt,t in {+2, 0, -2} kW '
        'corresponds to discharge, idle, and charge respectively. Discharging (P_batt = +2) '
        'reduces SoC by 0.20; charging (P_batt = -2) increases SoC by 0.20 per step, '
        'determining the step size relative to the [0.05, 0.95] safe operating window.')

    h2(doc, 'C. Markov Decision Process Formulation')
    body(doc,
        'The energy management problem is formulated as a discrete-time Markov Decision '
        'Process (MDP) defined by the tuple (S, A, R, gamma). The observation at timestep t '
        'is the four-dimensional state vector:')
    eq_line(doc, 's_t = [P_solar,t,  P_load,t,  SoC_t,  lambda_t]  in [0, 1]^4', 3)
    body(doc,
        'where P_solar,t and P_load,t are min-max normalized solar PV generation and '
        'household load, SoC_t is the battery State-of-Charge normalized to [0, 1], '
        'and lambda_t in {0.241, 0.463, 1.0} is the CEB tariff tier normalized by the '
        'peak tariff of Rs. 54/kWh (yielding 13/54 = 0.241 for off-peak, '
        '25/54 = 0.463 for daytime, and 1.0 for peak).')

    body(doc, 'The agent selects from three discrete actions at each timestep:', indent=False)
    eq_line(doc, 'A = {0: Charge (-2 kW),  1: Discharge (+2 kW),  2: Idle (0 kW)}', 4)

    body(doc, 'The reward function at each timestep is:', indent=False)
    eq_line(doc, 'r_t = -(E_grid,t x p_t / 100) - 0.5 * I[shield_t]', 5)
    body(doc,
        'where p_t in {13, 25, 54} Rs./kWh is the raw CEB tariff (distinct from the '
        'normalized lambda_t used in the state vector) and I[shield_t] in {0, 1} is an '
        'indicator variable set to 1 when the safety shield overrides the neural network '
        'action. The scaling factor 1/100 normalizes the reward to a range compatible with '
        'PPO gradient updates: with net loads in [0, 5] kWh and tariffs in [13, 54] '
        'Rs./kWh, the unscaled per-step cost lies in [0, 2.70] Rs., yielding per-step '
        'rewards in [-0.027, 0] before the shield penalty. This ensures the shield '
        'penalty (-0.5) does not dominate the cost signal at low-tariff timesteps, '
        'maintaining a balanced gradient signal throughout training.')

    h2(doc, 'D. Constrained MDP and Safety Constraints')
    body(doc,
        'The safety requirement is formalized as a Constrained MDP (CMDP) [12] that '
        'augments the standard MDP objective with a hard inequality constraint on the '
        'battery SoC:')
    eq_line(doc, '0.05 <= SoC_t <= 0.95,   for all t >= 0', 6)
    body(doc,
        'This constraint corresponds to the manufacturer-recommended operating limits '
        'for lithium-ion cells: the lower bound of 5% SoC prevents deep discharge, '
        'which causes irreversible capacity loss and accelerated electrode degradation [9], [23]; '
        'the upper bound of 95% SoC prevents thermal overcharge risk and the '
        'associated thermal runaway hazard [9], [23]. These bounds are conservative relative '
        'to the absolute [0%, 100%] physical limits, providing a 5% guard band at each '
        'extreme to accommodate modelling uncertainties and sensor noise. The constraint '
        'is also mandated by grid interconnection standards [20].')

    # =========================================================
    # IV. THE SQ-DRL FRAMEWORK
    # =========================================================
    h1(doc, 'IV. THE SQ-DRL FRAMEWORK')

    h2(doc, 'A. Design Philosophy and Framework Overview')
    body(doc,
        'The SQ-DRL framework is designed around a central principle: safety must be '
        'treated as an architectural guarantee rather than a training objective. The '
        'framework covers five sequential stages: environment simulation, two-tier '
        'safety enforcement, PPO policy training, INT8 post-training quantization, '
        'and HIL edge deployment. Fig. 1 illustrates the runtime inference architecture '
        'of the deployed system: state observations from the microgrid environment '
        '(solar PV, load demand, battery system) are transmitted as state data to the '
        'Edge Controller (Raspberry Pi 4), where the Quantized PPO Policy (INT8) '
        'produces a raw action. The Safety Shield Check validates the action against '
        'the SoC constraints and issues a safe control signal, completing the feedback loop.')
    fig_insert(doc, IMG_BLOCKDIAG, 1,
        'SQ-DRL runtime inference architecture. State data from the microgrid '
        'environment flows to the Edge Controller (Raspberry Pi 4), where the '
        'Quantized PPO Policy (INT8) generates a raw action validated by the Safety '
        'Shield Check before being applied as a safe control signal.',
        width=3.1)

    h2(doc, 'B. PPO Agent Architecture')
    body(doc,
        'The policy network is a two-layer multilayer perceptron (MLP) with architecture '
        '4 -> 64 -> 64 -> 3, mapping the four-dimensional state vector to a categorical '
        'action distribution over A. A separate critic network of identical architecture '
        '4 -> 64 -> 64 -> 1 estimates the state-value function V(s_t). Both networks use '
        'hyperbolic tangent (tanh) activations between hidden layers. The compact two-hidden-'
        'layer architecture is intentional: the four-dimensional observation space does not '
        'require hierarchical feature extraction, and the combined 9,220 trainable parameters '
        'yield an FP32 ONNX export of 41.1 KB -- well within the flash storage capacity of '
        'common embedded microcontrollers. The computational cost of inference scales to a '
        '4 GB LPDDR4 ARM processor without dedicated hardware acceleration.')

    body(doc, 'The PPO policy is trained with the clipped surrogate objective [15]:')
    eq_line(doc,
        'L^CLIP = E_t[ min( r_t(theta)*A_hat_t, clip(r_t(theta), 1-eps, 1+eps)*A_hat_t ) ]',
        7)
    body(doc,
        'where r_t(theta) = pi_theta(a_t | s_t) / pi_theta_old(a_t | s_t) is the '
        'probability ratio, A_hat_t is the Generalized Advantage Estimate (GAE) [15] '
        'with discount gamma = 0.99 and GAE parameter lambda = 0.95, and epsilon = 0.2 '
        'is the clip threshold. Training proceeds for 250,000 environment timesteps using '
        'the Adam optimizer with learning rate 3x10^-4, entropy coefficient 0.01, '
        'rollout buffer of 2,048 steps, and mini-batch size of 64. Episodes are initialized '
        'at random offsets within the NREL dataset and terminated after 168 timesteps '
        '(one simulated week). The initial battery SoC is fixed at 0.5 for all episodes.')

    h2(doc, 'C. Two-Tier Safety Architecture')
    body(doc,
        'The safety shield is a deterministic function that intercepts the neural network '
        'action a_t and replaces it with a safe override when the proposed action would '
        'immediately violate the SoC constraint (6). The complete piecewise shield function is:')
    eq_line(doc,
        'sigma_safe(a, SoC_t) = { 2 (Idle) if a=0 AND SoC_t>=0.95; '
        '2 (Idle) if a=1 AND SoC_t<=0.05; a otherwise }', 8)
    body(doc,
        'The shield requires exactly two floating-point comparisons and one conditional '
        'branch, with constant-time execution independent of network size. The boundary '
        'conditions use inclusive inequalities (>= and <=) to protect the exact constraint '
        'boundary itself. Following the shield, a post-physics hard clamp enforces '
        'constraint (6) on the resulting SoC as a post-condition of every environment step:')
    eq_line(doc, 'SoC_{t+1} = clip( SoC^raw_{t+1},  0.05,  0.95 )', 9)
    body(doc,
        'Tier 2 is necessary because Tier 1 addresses the immediately visible boundary '
        'but cannot account for all physically possible SoC exceedances. Consider a state '
        'where SoC_t = 0.93: a charge action (P_batt = -2 kW) passes Tier 1 (since '
        '0.93 < 0.95) but after physics produces SoC^raw = 0.93 + 0.20 = 1.13, clearly '
        'violating the upper bound. Tier 2 catches this residual case and clips it to 0.95. '
        'Together, Tier 1 and Tier 2 form a complete invariant: every SoC entering the next '
        'timestep satisfies (6) unconditionally, regardless of the neural network output. '
        'Quantification of the individual contribution of each tier (Tier 1 alone versus '
        'Tier 2 alone) is identified as a direction for future ablation work.')

    h2(doc, 'D. INT8 Post-Training Quantization')
    body(doc,
        'Following training, the PPO policy network is exported from PyTorch to ONNX '
        'FP32 format using torch.onnx.export(), then quantized to INT8 using ONNX '
        'Runtime\'s dynamic quantization utility (onnxruntime.quantization.quantize_dynamic()). '
        'Dynamic quantization does not require a representative calibration dataset: scale '
        'factors are computed from the actual weight values at conversion time, making it '
        'particularly suited to deployment scenarios where operational data is unavailable '
        'at export time. The INT8 conversion reduces the model file size from 41.1 KB '
        '(FP32) to 24.9 KB (INT8), a 39.4% reduction. A critical safety property of this '
        'pipeline is that INT8 rounding errors in the policy network outputs cannot '
        'compromise the safety invariant, since the two-tier architecture operates at the '
        'environment boundary -- not within the neural network. Even if INT8 rounding '
        'causes the policy to mis-rank two actions, the shield and clamp will still '
        'enforce constraint (6) on the resulting state transition.')

    h2(doc, 'E. HIL Deployment Architecture')
    body(doc,
        'The HIL deployment implements a client-server architecture. The Raspberry Pi 4 '
        '(1.8 GHz quad-core ARM Cortex-A72, 4 GB LPDDR4 RAM, running Raspberry Pi OS '
        '64-bit) hosts a Flask WSGI inference server that loads the INT8 ONNX model via '
        'ONNX Runtime and exposes a POST endpoint at /predict. The endpoint accepts a JSON '
        'payload {"state": [P_solar, P_load, SoC, lambda]} and returns '
        '{"action": int, "shield_activated": bool}. A desktop simulation client connects '
        'to the Raspberry Pi via a local 100 Mbps Ethernet link, transmitting the current '
        'state at each timestep and receiving the safe action for application to the '
        'environment physics. Input validation at the API boundary enforces four checks '
        'prior to inference: state field presence, list length of four, numeric elements, '
        'and SoC clamping to [0, 1] to prevent out-of-distribution inputs.')

    # =========================================================
    # V. EXPERIMENTAL SETUP
    # =========================================================
    h1(doc, 'V. EXPERIMENTAL SETUP')

    h2(doc, 'A. Dataset and Simulation Environment')
    body(doc,
        'The simulation environment is built on a custom OpenAI Gymnasium [18] environment '
        'driven entirely by real secondary data. Solar generation profiles are sourced from '
        'the National Renewable Energy Laboratory (NREL) 2020 National Solar Radiation '
        'Database (NSRDB) [19], which provides 8,784 hourly observations of PV power '
        'generation potential for a complete meteorological year (2020 being a leap year: '
        '366 days x 24 hours = 8,784 hours). The NSRDB dataset used corresponds to a '
        'representative tropical location consistent with the Sri Lankan deployment target; '
        'the specific geographic applicability and generalization to other climates is '
        'acknowledged as a limitation in Section VII-D. NREL data was selected over '
        'synthetic bell-curve solar profiles specifically because it captures real-world '
        'irradiance variability including cloud cover transients, seasonal degradation '
        'curves, and inter-day variability patterns critical for exposing the agent to the '
        'full distribution of conditions encountered in a real residential deployment.')

    body(doc,
        'The data preprocessing pipeline applies three sequential transformations before '
        'data enters the Gymnasium environment. Step 1 -- Temporal Alignment: each of '
        'the 8,784 hourly observation indices is mapped to a 24-hour clock position '
        '(hour modulo 24), enabling the CEB tariff lookup dictionary to inject the correct '
        'tier value lambda_t for that timestep. This mapping preserves the full annual '
        'temporal structure without requiring explicit date/time parsing. Step 2 -- Missing '
        'Value Imputation: the raw NREL CSV contains fewer than 0.1% of observations '
        'affected by sensor gaps or transmission errors. These are resolved through linear '
        'interpolation between adjacent valid readings, preventing NaN propagation into the '
        'PyTorch matrix multiplications that drive policy gradient updates. Step 3 -- '
        'Min-Max Normalisation: raw solar generation and household load values (in kW) '
        'are independently normalised to the continuous range [0, 1] using dataset-wide '
        'minimum and maximum values. This step is essential for PPO training stability: '
        'unnormalised inputs spanning different orders of magnitude cause disproportionate '
        'gradient magnitudes across the input layer, slowing convergence and introducing '
        'training instability.')

    h2(doc, 'B. Training Configuration')
    body(doc,
        'The PPO agent is trained using the Stable-Baselines3 [16] implementation with '
        'hyperparameters selected based on standard recommendations for tabular-scale '
        'observation spaces [16]. The complete hyperparameter configuration is summarized '
        'in Table II. Training is conducted on a Windows 10 desktop with an Intel Core '
        'i7-10700 CPU (16 GB DDR4 RAM); no GPU acceleration is required given the small '
        'network size. The complete training run completes in approximately 8.5 minutes '
        '(single run; random seed 42 for NumPy, PyTorch, the Gymnasium environment, and '
        'the SB3 model constructor (PPO(..., seed=42))). Results are reported from this '
        'single training run; characterization across multiple seeds is identified as '
        'future work, noting that the low-dimensional observation space and strong tariff '
        'signal typically produce stable convergence. Training convergence curves showing '
        'cumulative reward over 250,000 timesteps are available in the project repository '
        '(https://github.com/Ranu660/sq-drl-microgrid).')

    body(doc,
        'The technology stack was selected to close the gap between high-performance '
        'desktop training and resource-constrained edge deployment. PyTorch was chosen '
        'over TensorFlow as the core deep learning framework because its dynamic '
        'computation graph allows custom safety logic -- specifically, the pre-action '
        'shield and the modified environment step -- to be integrated directly into the '
        'training loop without graph recompilation. Stable-Baselines3 [16] was adopted '
        'to avoid implementing PPO and DQN gradient algorithms from scratch: it provides '
        'reproducible, benchmarked reference implementations that isolate the research '
        'contribution (the safety architecture and quantization pipeline) from the risk '
        'of introducing defects in standard RL mechanics. Flask was selected as the '
        'HIL inference server framework specifically because of its low process footprint: '
        'unlike production WSGI servers, a single-worker Flask instance does not spawn '
        'additional threads or processes that would compete with the ONNX Runtime '
        'inference engine for CPU time on the Raspberry Pi 4, keeping measured latency '
        'representative of inference cost rather than scheduling overhead. The cross-'
        'platform nature of the Python stack -- identical source running on Windows '
        'during training and on Raspberry Pi OS (ARM64 Debian) during deployment -- '
        'eliminates one class of Sim2Real discrepancy arising from framework or runtime '
        'differences between training and inference environments.')

    table_caption(doc, 'TABLE II\nPPO Hyperparameter Configuration')
    add_table(doc,
        ['Hyperparameter', 'Value', 'Justification'],
        [
            ['Training timesteps',       '250,000',   'Standard budget for tabular-scale MDP'],
            ['Episode length',           '168 steps',  '1 simulated week; full tariff cycle'],
            ['Rollout buffer (n_steps)', '2,048',      'SB3 PPO default; stable GAE estimate'],
            ['Mini-batch size',          '64',         'Balanced gradient variance'],
            ['PPO clip (eps)',           '0.2',         'Standard clipping threshold [15]'],
            ['Discount (gamma)',         '0.99',        'Long-horizon tariff arbitrage'],
            ['GAE lambda',               '0.95',        'Low-variance advantage estimate'],
            ['Learning rate',            '3e-4',        'Adam optimizer standard rate'],
            ['Entropy coefficient',      '0.01',        'Exploration encouragement'],
            ['Network architecture',     '[64, 64]',   'Compact for edge deployment'],
            ['Activation function',      'tanh',        'Bounded output for stable training'],
            ['Random seed',              '42',          'NumPy, PyTorch, Gymnasium, SB3'],
        ], fontsize=8)

    h2(doc, 'C. Baseline Agents')
    body(doc,
        'Three baseline agents are evaluated against SQ-DRL. '
        'The Rule-Based Controller applies a deterministic threshold policy: charge when '
        'the CEB tariff is at the off-peak rate (Rs. 13/kWh) and SoC < 0.95; discharge '
        'when the tariff is at the peak rate (Rs. 54/kWh) and SoC > 0.05; idle otherwise. '
        'This represents the dominant industrial EMS approach and provides an interpretable '
        'lower bound on DRL performance. '
        'The DQN baseline [14] is trained for 250,000 steps using experience replay with a '
        'buffer size of 100,000 transitions and epsilon-greedy exploration decaying from 1.0 '
        'to 0.05 over the first 25,000 steps (exploration_fraction = 0.10). The DQN network '
        'architecture is identical to the SQ-DRL policy network (4-64-64-3). Both DQN and '
        'the Rule-Based Controller are equipped with the same two-tier safety architecture '
        'as SQ-DRL to ensure that performance differences reflect policy quality rather than '
        'safety mechanism differences.')

    body(doc,
        'The Unsafe PPO ablation agent is architecturally identical to SQ-DRL but '
        'operates without the two-tier safety architecture -- neither the shield (8) nor '
        'the clamp (9) is applied -- allowing the SoC to evolve freely. This agent uses '
        'the same trained policy weights as SQ-DRL; only the environment wrapper is '
        'modified, ensuring behavioral differences are attributable to the safety '
        'architecture rather than to policy differences. This agent is used exclusively '
        'for the ablation study (Section VI-D) and is not intended for deployment.')

    h2(doc, 'D. Evaluation Protocol')
    body(doc,
        'To provide statistically representative results, all agents are evaluated across '
        'five 72-hour deterministic windows spanning different seasons of the NREL year: '
        'offset 720 (day ~30, winter), offset 2160 (day ~90, spring), offset 4200 '
        '(day ~175, summer -- the primary analysis window), offset 6240 (day ~260, autumn), '
        'and offset 7920 (day ~330, late autumn). The initial battery SoC is fixed at 0.5 '
        'for all agents and all windows to provide identical starting conditions. Mean and '
        'standard deviation are reported across the five windows as the primary performance '
        'metrics. The primary analysis window (offset 4200) is additionally used for the '
        'ablation study, HIL scenario analysis, and SoC trajectory visualization, as this '
        'window corresponds to strong summer solar generation providing the most diverse '
        'agent behavior for qualitative analysis.')

    body(doc,
        'The primary evaluation metrics are: total grid electricity cost (Rs.) over 72 hours, '
        'mean cost across five windows (Rs.), number of SoC violations (timesteps with '
        'SoC < 0.05 or SoC > 0.95), and safety shield activation count. Edge performance '
        'metrics are measured separately under HIL conditions: average end-to-end inference '
        'latency (ms), maximum observed latency (ms), ONNX model file size (KB), and SoC '
        'violations under HIL inference.')

    # =========================================================
    # VI. RESULTS AND EVALUATION
    # =========================================================
    h1(doc, 'VI. RESULTS AND EVALUATION')

    h2(doc, 'A. Grid Cost Performance -- Multi-Window Evaluation')
    body(doc,
        'Table III presents the quantitative performance comparison across five seasonal '
        '72-hour evaluation windows. SQ-DRL achieves a mean total grid electricity cost of '
        'Rs. 1,059.32 +/- Rs. 234.83, representing a 23.30% reduction relative to the '
        'rule-based threshold controller (Rs. 1,381.19 +/- Rs. 194.89) and a 63.36% '
        'reduction relative to the DQN baseline (Rs. 2,891.20 +/- Rs. 144.50). SQ-DRL '
        'achieves zero SoC violations across all five windows, confirming that the safety '
        'architecture maintains its invariant guarantee under seasonal variability. '
        'A one-sided Wilcoxon signed-rank test confirms that SQ-DRL achieves statistically '
        'significant cost reductions relative to both baselines (W=15, p=0.031 versus '
        'rule-based; W=15, p=0.031 versus DQN; n=5 paired windows), with large effect '
        'sizes (Cohen\'s d=3.35 versus rule-based; d=8.57 versus DQN) and consistent '
        'superiority across all five evaluation windows.')

    body(doc,
        'To characterise the within-window cost dynamics, the primary evaluation window '
        '(offset 4200, summer) provides per-hour granularity: SQ-DRL incurs an average '
        'hourly grid cost of Rs. 17.78, compared to Rs. 40.05 for the DQN baseline -- '
        'a difference of Rs. 22.27 per operating hour. Compounded across 72 hours, this '
        'per-hour gap produces a total saving of Rs. 1,603.33 relative to the DQN baseline '
        'in this single window. The progressive nature of this saving -- accumulating '
        'across each of the three complete day-night tariff cycles contained within the '
        '72-hour window -- is illustrated by the monotonically widening gap in the '
        'cumulative cost plot (Fig. 3).')

    body(doc,
        'The DQN baseline consistently incurs costs more than double those of the '
        'rule-based controller across all windows, reflecting the well-documented policy '
        'collapse of off-policy value-based methods under non-stationary reward '
        'distributions [1]. The epsilon-greedy schedule employed -- decaying to epsilon=0.05 '
        'after 25,000 of 250,000 total steps -- leaves the agent in near-greedy exploitation '
        'for 90% of training before the policy has discovered profitable arbitrage behavior '
        'under the tariff structure. This prematurely locks the agent into the '
        'low-risk idle strategy (89% idle rate), consistent with the advantage reported for '
        'on-policy gradient methods in ToU-structured environments [3], [22].')

    table_caption(doc, 'TABLE III\nMulti-Window Performance Comparison (Mean +/- Std, 5 Windows)')
    add_table(doc,
        ['Metric', 'SQ-DRL (PPO)', 'Rule-Based', 'DQN Baseline'],
        [
            ['Mean Cost (Rs.)',  '1,059.32',        '1,381.19',       '2,891.20'],
            ['Std Dev (Rs.)',    '+/-234.83',        '+/-194.89',      '+/-144.50'],
            ['Min Cost (Rs.)',   '809.34',           '1,177.08',       '2,734.84'],
            ['Max Cost (Rs.)',   '1,280.08',         '1,634.45',       '3,127.73'],
            ['vs Rule-Based',    '-23.30%',          '--',             '+109.2%'],
            ['vs DQN',           '-63.36%',          '-52.22%',        '--'],
            ['SoC Violations',  '0 (all windows)', '0 (all windows)', '0 (all windows)'],
        ], fontsize=8)

    body(doc,
        'Table IV presents the per-window breakdown, demonstrating consistent SQ-DRL '
        'superiority across all seasons. The performance advantage is most pronounced in '
        'winter (offset 720: Rs. 813.08 vs Rs. 1,177.08 rule-based, 31.0% reduction) '
        'where low solar generation makes efficient battery management more critical, '
        'and most modest in summer (offset 4200: Rs. 1,280.08 vs Rs. 1,431.38, 10.6%) '
        'where abundant solar generation makes both policies more effective.')

    table_caption(doc, 'TABLE IV\nPer-Window Cost Breakdown (Rs.) -- 72-Hour Evaluation')
    add_table(doc,
        ['Window', 'Season', 'SQ-DRL', 'Rule-Based', 'DQN'],
        [
            ['Offset 720',  'Winter',       '813.08',   '1,177.08', '2,840.05'],
            ['Offset 2160', 'Spring',      '1,270.45',  '1,634.45', '2,869.98'],
            ['Offset 4200', 'Summer',      '1,280.08',  '1,431.38', '2,883.41'],
            ['Offset 6240', 'Autumn',      '1,123.63',  '1,470.59', '3,127.73'],
            ['Offset 7920', 'Late Autumn',   '809.34',  '1,192.46', '2,734.84'],
        ], fontsize=8)

    fig_insert(doc, IMG_COST_BAR, 2,
        'Total grid cost comparison over the primary 72-hour evaluation window (offset 4200): '
        'SQ-DRL Rs. 1,280.08 vs Rule-Based Rs. 1,431.38 vs DQN Rs. 2,883.41.',
        width=2.8)

    fig_insert(doc, IMG_CUMCOST, 3,
        'Cumulative grid cost over the primary 72-hour evaluation window. The green shaded '
        'area represents the cumulative cost saving of SQ-DRL over DQN. '
        'The gap widens with each successive tariff cycle.',
        width=3.1)

    h2(doc, 'B. Safety Compliance and Shield Analysis')
    body(doc,
        'Over all five evaluation windows, SQ-DRL records zero SoC violations, confirming '
        'that the two-tier safety architecture maintains battery operation within the '
        'permissible [0.05, 0.95] range regardless of seasonal irradiance conditions or '
        'the underlying policy\'s decisions. Analysis of the primary window (offset 4200) '
        'shows the SQ-DRL safety shield activates twice -- both activations in the third '
        'day when the SoC approaches 0.94 during an aggressive off-peak charging sequence. '
        'The DQN and rule-based baselines record zero shield activations, consistent with '
        'their less aggressive battery cycling strategies. The low shield activation count '
        '(2 out of 72 timesteps, 2.8% of the primary window) demonstrates that the PPO '
        'policy has largely internalized safe behavior through the training-time penalty, '
        'using the shield only as a safety net for edge cases.')

    body(doc,
        'Fig. 4 presents the SoC trajectories of all three agents across the primary '
        '72-hour window. The SQ-DRL SoC executes three clearly defined charge-discharge '
        'cycles -- one per evaluation day -- oscillating between approximately 15% and '
        '85% SoC. Each cycle corresponds directly to the CEB tariff structure: SoC rises '
        'during nighttime off-peak periods (Rs. 13/kWh) and periods of high solar '
        'generation, then falls sharply during the evening peak window (Rs. 54/kWh) as '
        'the agent discharges stored energy to displace grid import. The 37.5% active '
        'decision rate (15.3% charge + 22.2% discharge across 72 timesteps) represents '
        'the agent\'s learned strategy of selective engagement: it acts decisively during '
        'the economically significant off-peak and peak windows while remaining idle '
        'during intermediate daytime periods where the arbitrage margin (Rs. 25/kWh) '
        'is insufficient to justify battery cycling. The DQN SoC is comparatively flat, '
        'drifting around 0.50 with minimal cycling, confirming the passive idle-dominant '
        'strategy. The Unsafe PPO trajectory (rightmost panel) repeatedly breaches both '
        'bounds -- reaching SoC = 0% and SoC = 100% -- visualising the 33 violations '
        'quantified in the ablation study.')
    fig_insert(doc, IMG_SOC_CMP, 4,
        'Battery SoC comparison across all three agents over the primary 72-hour window. '
        'Left: SQ-DRL (safe, zero violations). Centre: DQN baseline (passive). '
        'Right: Unsafe PPO ablation (33 violations -- red zones indicate battery damage region).',
        width=3.1)

    fig_insert(doc, IMG_SQDRL_TL, 5,
        'SQ-DRL (Safe PPO) 72-hour load-balancing timeline. Battery SoC oscillates '
        'within the 5%--95% safety envelope (red dashed bounds). Background shading '
        'indicates CEB tariff periods. '
        'Total grid cost: Rs. 1,280.08 | SoC violations: 0 | Shield activations: 2.',
        width=3.1)

    fig_insert(doc, IMG_DQN_TL, 6,
        'DQN baseline 72-hour load-balancing timeline. SoC remains near 0.50 with '
        'minimal cycling, confirming the passive idle-dominant strategy. '
        'Total grid cost: Rs. 2,883.41 | SoC violations: 0 | Shield activations: 0.',
        width=3.1)

    h2(doc, 'C. Action Distribution and Energy Arbitrage Strategy')
    body(doc,
        'A qualitative analysis of the SQ-DRL action sequence on the primary window reveals '
        'a three-phase arbitrage strategy aligned with the CEB ToU structure. During off-peak '
        'hours (22:00--06:00, Rs. 13/kWh), the agent predominantly selects Charge. During '
        'daytime hours (06:00--18:30, Rs. 25/kWh), the agent transitions to mixed '
        'Charge/Idle behavior. During peak hours (18:30--22:00, Rs. 54/kWh), the agent '
        'predominantly selects Discharge. This three-phase strategy maximizes the energy '
        'arbitrage margin (Rs. 54 - Rs. 13 = Rs. 41/kWh). The 63% idle rate reflects '
        'periods where no economic benefit is available. Fig. 7 compares the complete action '
        'distribution of SQ-DRL and DQN over the primary 72-hour window.')
    fig_insert(doc, IMG_ACTDIST, 7,
        'Action distribution comparison: SQ-DRL vs. DQN baseline over 72 hours. '
        'SQ-DRL exhibits an active arbitrage strategy (15% charge, 22% discharge, 63% idle) '
        'versus DQN\'s predominantly passive behavior (4% charge, 7% discharge, 89% idle).',
        width=3.0)

    h2(doc, 'D. Ablation Study -- Contribution of the Safety Architecture')
    body(doc,
        'Table V presents the ablation study results on the primary window (offset 4200), '
        'comparing SQ-DRL against the Unsafe PPO agent -- the identical trained policy '
        'executing without the two-tier safety architecture.')

    table_caption(doc, 'TABLE V\nAblation Study -- Safe vs. Unsafe PPO Agent (Offset 4200)')
    add_table(doc,
        ['Metric', 'SQ-DRL (Safe PPO)', 'Unsafe PPO (Ablation)', 'DQN (Baseline)'],
        [
            ['Total Grid Cost (Rs.)',  '1,280.08',   '1,064.08',   '2,883.41'],
            ['SoC Violations',          '0',          '33',          '0'],
            ['Violation Rate (%)',       '0.0%',       '45.8%',       '0.0%'],
            ['Safety Shield Fires',     '2',          '0 (absent)',   '0'],
            ['Safety Premium (Rs.)',    '216.00',      '--',           '--'],
            ['Safety Premium (%)',      '16.9%',       '--',           '--'],
        ], fontsize=8)

    body(doc,
        'The ablation reveals two findings. First, the Unsafe PPO agent produces 33 SoC '
        'violations over 72 hours (45.8% violation rate). The unconstrained agent drives '
        'the battery repeatedly to full charge (SoC > 1.00) and complete discharge '
        '(SoC < 0.00) across all three evaluation days, as shown in Fig. 8. This '
        'empirically confirms that the soft training penalty of -0.5 per shield activation '
        'in equation (5) is insufficient to prevent violations when the economic gradient '
        'of cost minimization is strong enough, validating the necessity of hard architectural '
        'enforcement.')
    fig_insert(doc, IMG_ABLATION, 8,
        'SoC trajectory of the Unsafe PPO ablation agent (PPO without hard constraints). '
        'Pink regions: battery damage zones (SoC < 0.05 or SoC > 0.95). '
        '33 SoC violations across the 72-hour window (45.8% violation rate).',
        width=3.1)

    body(doc,
        'Second, the Unsafe PPO achieves a lower total grid cost (Rs. 1,064.08) than '
        'the safe SQ-DRL agent (Rs. 1,280.08). This cost paradox arises because removing '
        'the [0.05, 0.95] SoC constraint expands the effective battery capacity from '
        '9 kWh (0.05--0.95 range) to the full physical 10 kWh. The difference -- '
        'Rs. 216.00 per 72-hour window (16.9%) -- constitutes the safety compliance '
        'premium: the economic cost of enforcing battery safety constraints under this '
        'tariff structure and BESS configuration. This measurement provides a concrete '
        'numerical instance of the theoretical CMDP constraint cost established by '
        'Altman [12], translating an abstract theoretical result into an engineering '
        'design parameter for microgrid system designers.')

    h2(doc, 'E. Edge Deployment and Quantization Performance')
    body(doc,
        'Table VI summarizes the HIL edge deployment results. The INT8 quantized model '
        'achieves an average end-to-end inference latency of 0.1420 ms on the Raspberry '
        'Pi 4, measured across 50 consecutive API calls under a controlled single-process '
        'load. This latency is 352 times below the 50 ms real-time requirement, providing '
        'a safety margin of 49.86 ms. The maximum observed latency across all HIL test '
        'scenarios is below 1.0 ms. These measurements were obtained under controlled '
        'single-process conditions with 50 samples; production deployments with concurrent '
        'logging and communication processes may increase latency, and tail latency '
        'characterization (99th percentile) over a larger sample population (n >= 1,000) '
        'is identified as a direction for future validation work.')

    table_caption(doc, 'TABLE VI\nEdge Inference Performance -- Raspberry Pi 4 HIL Evaluation')
    add_table(doc,
        ['Metric', 'Measured Value', 'Requirement', 'Margin'],
        [
            ['Average Inference Latency', '0.1420 ms',    '< 50 ms',  '49.86 ms'],
            ['Maximum Inference Latency', '< 1.0 ms',     '< 50 ms',  '> 49 ms'],
            ['FP32 ONNX Model Size',      '41.1 KB',      '--',       '--'],
            ['INT8 ONNX Model Size',      '24.9 KB',      '--',       '--'],
            ['Size Reduction',            '39.4%',         '--',       '--'],
            ['SoC Violations (HIL)',       '0',             '0',        '--'],
            ['Sample Size',               '50 API calls',  '--',       '--'],
            ['Target Hardware',           'RPi 4 (4GB)',   '--',       '--'],
        ], fontsize=8)

    h2(doc, 'F. HIL Scenario Analysis')
    body(doc,
        'The HIL validation comprises five operational scenarios designed to exercise '
        'the agent across economically distinct and safety-critical conditions. '
        'Table VII summarizes the scenario configurations. All five scenarios are '
        'evaluated under both FP32 and INT8 model variants, and both produce identical '
        'actions in all scenarios, confirming that INT8 quantization does not alter '
        'decision quality under any tested condition.')

    table_caption(doc, 'TABLE VII\nHIL Cross-Scenario Analysis -- Agent Decision Comparison')
    add_table(doc,
        ['Scenario', 'State [Sol, Load, SoC, Tariff]', 'SQ-DRL', 'Rule-Based', 'DQN'],
        [
            ['Peak Shaving',    '[0.5, 0.8, 0.90, 1.00]',  'Discharge', 'Discharge', 'Idle'],
            ['Cheap Hoarding',  '[0.2, 0.1, 0.15, 0.24]',  'Charge',    'Charge',    'Idle'],
            ['Solar Priority',  '[0.9, 0.2, 0.40, 0.46]',  'Charge',    'Idle*',     'Idle'],
            ['Safety Override', '[0.3, 0.9, 0.04, 1.00]',  'Idle**',    'Idle',      'Idle'],
            ['Idle Stability',  '[0.4, 0.4, 0.60, 0.46]',  'Idle',      'Idle',      'Idle'],
        ], fontsize=8)
    body(doc,
        '* Rule-based does not capture solar surplus at daytime rate. '
        '** Shield activation: neural network proposed Discharge; shield overrides to Idle '
        'since SoC = 0.04 < 0.05 threshold.',
        indent=False)

    body(doc,
        'SQ-DRL produces the correct economically optimal action in all five scenarios, '
        'and the INT8 model produces identical decisions to the FP32 model in every case -- '
        'confirming that quantization does not alter the decision boundary of the learned '
        'policy under any tested condition. The scenarios collectively exercise five '
        'distinct aspects of the control problem. The Peak Shaving scenario (SoC = 90%, '
        'tariff = Rs. 54/kWh) verifies that the PPO policy has learned to discharge at '
        'the economically optimal moment; the DQN agent\'s Idle decision in this scenario '
        'forfeits the full Rs. 54/kWh arbitrage margin. The Cheap Hoarding scenario '
        '(SoC = 15%, tariff = Rs. 13/kWh) verifies charge-at-off-peak behavior, '
        'matching the optimal threshold-controller strategy. The Solar Priority scenario '
        '(solar = 4.5 kW, load = 1.0 kW, SoC = 40%, tariff = Rs. 25/kWh) verifies '
        'that the PPO policy captures solar surplus at the intermediate tariff -- a '
        'scenario the rule-based controller misses because Rs. 25/kWh falls below its '
        'fixed charge threshold (Rs. 13/kWh). The Safety Override scenario (SoC = 4%, '
        'below the 5% lower bound) is the most critical: the neural network proposes '
        'Discharge, but the Tier 1 shield immediately detects the boundary violation '
        'and returns Idle -- demonstrating that the safety invariant holds on quantized '
        'INT8 weights deployed on ARM hardware, not only in simulation. The Idle '
        'Stability scenario verifies that the agent does not over-trade when no '
        'profitable arbitrage opportunity is present.')

    h2(doc, 'G. Framework Validation Against Research Objectives')
    body(doc,
        'Table VIII maps the four research objectives that motivated the SQ-DRL framework '
        'design to the specific experimental outcomes that satisfy each objective. The '
        'mapping confirms that all four objectives are met by the results reported in '
        'Sections VI-A through VI-F.')

    table_caption(doc, 'TABLE VIII\nResearch Objectives vs. Experimental Outcomes')
    add_table(doc,
        ['Objective', 'Criterion', 'Achieved Outcome', 'Evidence'],
        [
            ['RO1: Soft-constraint\nlimitations',
             'Empirical violations\nwith soft penalties',
             '33 SoC violations\n(45.8%) in ablation',
             'Sec. VI-D,\nTable V'],
            ['RO2: Two-tier safety\narchitecture',
             'Zero violations in\nsafe mode',
             '0 violations across\nall 5 windows',
             'Sec. VI-A,\nVI-B'],
            ['RO3: INT8 edge\ndeployment on RPi 4',
             'Sub-50ms latency;\nmodel compression',
             '0.1420 ms; 39.4%\nsize reduction',
             'Sec. VI-E,\nTable VI'],
            ['RO4: SQ-DRL vs.\nbaselines',
             'Superior cost with\nzero violations',
             '23.30% vs rule-based;\n63.36% vs DQN',
             'Sec. VI-A,\nTables III-IV'],
        ], fontsize=8)

    body(doc,
        'The four objectives collectively answer the central research question: whether '
        'deterministic safety enforcement, edge model compression, and competitive cost '
        'reduction can be achieved simultaneously within a single DRL framework on '
        'resource-constrained hardware. The results demonstrate that these three '
        'requirements are not mutually exclusive -- the architectural decoupling of '
        'safety enforcement from the policy gradient (Section VII-B) is the design '
        'principle that enables all four objectives to be satisfied concurrently. '
        'Specifically, RO1 establishes the necessity of the hard architecture (the '
        'soft penalty alone produces 33 violations); RO2 confirms the architecture '
        'eliminates violations entirely; RO3 confirms the compressed model meets the '
        'real-time constraint with a 352-fold margin; and RO4 confirms that the safety '
        'premium (Rs. 216.00 per 72-hour window, 16.9%) is the only cost incurred '
        'relative to an unconstrained policy, while SQ-DRL still substantially '
        'outperforms both industrial and DRL baselines in absolute cost.')

    # =========================================================
    # VII. DISCUSSION
    # =========================================================
    h1(doc, 'VII. DISCUSSION')

    h2(doc, 'A. Economic Rationality of the Safety Compliance Premium')
    body(doc,
        'The Rs. 216.00 safety premium per 72-hour window provides a concrete numerical '
        'instance of the CMDP constraint cost [12] in the residential microgrid domain. '
        'Expressed as a daily rate, the premium amounts to Rs. 72.00/day of additional '
        'grid expenditure incurred by operating the BESS within the safe [0.05, 0.95] '
        'SoC window. Contrasted against the capital cost of a residential 10 kWh '
        'lithium-ion BESS -- approximately Rs. 150,000--250,000 for a quality installation '
        'in Sri Lanka -- and the well-documented 20--30% permanent capacity loss caused '
        'by repeated deep-discharge and overcharge cycles [9], [23], the safety premium '
        'is economically rational over any deployment horizon exceeding a few months.')

    h2(doc, 'B. The Architectural Decoupling Principle')
    body(doc,
        'A key architectural insight of SQ-DRL is that safety must be '
        'structurally decoupled from the learning process. When safety is embedded in '
        'the reward function as a penalty term, it becomes part of the optimization landscape '
        'that the policy gradient attempts to navigate. The ablation result -- 33 violations '
        'in 72 hours with the same PPO policy trained with a -0.5 shield penalty -- '
        'empirically confirms that this trade-off is resolved in favor of cost minimization '
        'under strong economic gradients. The two-tier architecture inverts this relationship: '
        'safety is enforced unconditionally at the environment boundary, so the policy '
        'gradient optimizes purely over the safe action space. The safety guarantees are '
        'also policy-agnostic: a system operator can update, retrain, or replace the PPO '
        'policy without any safety re-verification, since the two-tier mechanism operates '
        'independently of the network weights [12].')

    h2(doc, 'C. Practical Deployment Implications for Developing-World Microgrids')
    body(doc,
        'The 0.1420 ms average inference latency confirms that all AI inference can be '
        'performed locally on the Raspberry Pi 4 without cloud connectivity -- a critical '
        'requirement for residential microgrid deployments in rural and semi-urban Sri Lanka '
        'where network access may be intermittent or unavailable. The local inference '
        'architecture also reduces cybersecurity exposure: the control policy executes on '
        'a device within the residential premises, and the API is exposed only on the local '
        'network. Only instantaneous state values (solar power, load, SoC, tariff tier) are '
        'processed, with no historical household consumption data transmitted beyond the '
        'local network boundary, preserving occupant privacy by design.')

    body(doc,
        'The INT8 compression from 41.1 KB to 24.9 KB reduces storage requirements, enabling '
        'investigation of deployment on more constrained hardware than the Raspberry Pi 4. '
        'The STM32H7 microcontroller family offers 2 MB flash and 1 MB RAM at low unit cost; '
        'future work could investigate whether the 24.9 KB INT8 model executes correctly '
        'under the ONNX Runtime Micro backend on this class of device, which would require '
        'dedicated compatibility validation before any deployment claim could be made.')

    h2(doc, 'D. Limitations and Future Work')
    body(doc,
        'Several limitations of the current framework define the agenda for future work. '
        'First, while the five-window multi-seasonal evaluation provides substantially '
        'stronger evidence than a single-window result, it does not constitute a full '
        'annual evaluation. Future work will extend to full-year rolling 72-hour windows '
        'with statistical significance testing to comprehensively characterize seasonal '
        'performance variation.')

    body(doc,
        'Second, the battery model (equation 2) omits charging and discharging efficiency '
        'losses and assumes constant capacity. Real lithium-ion cells exhibit round-trip '
        'efficiency losses of typically 5--10%, voltage-dependent internal resistance, '
        'and cycle-number-dependent capacity degradation [23]. Integrating a physics-based '
        'battery model would enable the agent to optimize for battery longevity alongside '
        'operational cost, and would also quantify how the simplified efficiency assumption '
        'affects the reported safety premium.')

    body(doc,
        'Third, all results are reported from a single training run (random seed 42). '
        'Characterization of performance variance across multiple random seeds is '
        'identified as a priority for future work to provide complete reproducibility '
        'guarantees. Fourth, the HIL latency was measured under controlled single-process '
        'conditions with 50 API call samples. Production-grade validation requires '
        'characterization under realistic multi-process deployment conditions with a larger '
        'sample size (n >= 1,000) to robustly estimate tail latency behavior. Future work '
        'will also investigate the individual contribution of each safety tier through '
        'dedicated Tier 1-only and Tier 2-only ablation experiments, quantization-aware '
        'training (QAT) for 4-bit compression, and pilot deployment on a live residential '
        'microgrid in Sri Lanka. Finally, the NREL dataset represents a specific geographic '
        'location; generalization to other climates and load profiles requires retraining '
        'with locally appropriate meteorological data.')

    h2(doc, 'E. Sim2Real Fidelity and Deployment Robustness')
    body(doc,
        'A fundamental challenge in transitioning simulation-trained DRL policies to '
        'physical hardware is the Sim2Real gap: discrepancies between the simulated '
        'environment and the physical deployment that can cause performance degradation '
        'or safety failures not observed in simulation. For the SQ-DRL framework, '
        'three classes of Sim2Real discrepancy are relevant. First, battery physics '
        'fidelity: the simulation uses a linear SoC model with no efficiency losses or '
        'capacity degradation (Section III-B), while real lithium-ion cells exhibit '
        'voltage-dependent internal resistance and cycle-dependent capacity fade [23]. '
        'Second, communication latency: the simulation assumes instantaneous state '
        'observation, while the HIL deployment routes state data through a REST API '
        'over a 100 Mbps local Ethernet link, introducing a round-trip communication '
        'overhead that is absent from simulation. Third, OS scheduling variability: '
        'the Raspberry Pi OS general-purpose scheduler may preempt the Flask inference '
        'process to service kernel tasks, introducing jitter in the response time '
        'not modeled in simulation.')

    body(doc,
        'The SQ-DRL architecture mitigates Sim2Real risk through two design choices. '
        'The two-tier safety architecture provides a hardware-side safety backstop '
        'that operates independently of policy quality: even if Sim2Real discrepancies '
        'cause the PPO policy to produce suboptimal actions on physical hardware, the '
        'Tier 1 shield and Tier 2 clamp continue to enforce the SoC constraint '
        'deterministically. The measured HIL inference latency of 0.1420 ms with a '
        '49.86 ms safety margin confirms that OS scheduling jitter -- typically '
        'sub-millisecond on a lightly loaded Raspberry Pi -- poses no threat to '
        'the 50 ms real-time requirement. The cross-platform Python stack '
        '(identical source on Windows training and ARM64 Raspberry Pi OS deployment) '
        'eliminates a further class of Sim2Real discrepancy arising from '
        'framework-level differences. Together, these properties demonstrate that '
        'the SQ-DRL HIL validation constitutes a meaningful Sim2Real robustness '
        'test -- not merely a software simulation relabeled as hardware validation.')

    # =========================================================
    # VIII. CONCLUSION
    # =========================================================
    h1(doc, 'VIII. CONCLUSION')

    body(doc,
        'This paper presented SQ-DRL, a Safe and Quantized Deep Reinforcement Learning '
        'framework that simultaneously addresses three identified research gaps in '
        'DRL-based microgrid energy management: the impossibility of deterministic safety '
        'guarantees with soft-constrained DRL, the absence of edge-specific model '
        'compression for safety-critical RL policies, and the lack of Hardware-in-the-Loop '
        'validation of embedded DRL inference. The framework introduces a two-tier '
        'deterministic safety architecture that enforces the BESS State-of-Charge constraint '
        'as an architectural invariant, INT8 PTQ via ONNX Runtime achieving a 39.4% model '
        'compression while preserving all safety guarantees, and full end-to-end HIL '
        'validation on a Raspberry Pi 4 at 0.1420 ms average inference latency '
        '(352x below the 50 ms real-time requirement, 49.86 ms margin).')

    body(doc,
        'Evaluation across five seasonal 72-hour windows using real NREL solar irradiance '
        'data and CEB Time-of-Use tariffs demonstrates a mean 23.30% grid cost reduction '
        'relative to an industrial rule-based threshold controller and a 63.36% reduction '
        'relative to a DQN baseline, with zero SoC violations across all evaluation windows. '
        'Statistical significance is confirmed by a one-sided Wilcoxon signed-rank test '
        '(p=0.031, n=5) with large effect sizes (Cohen\'s d=3.35 versus rule-based; '
        'd=8.57 versus DQN). The ablation study empirically demonstrates that soft reward '
        'penalties are insufficient to prevent safety violations at runtime, producing '
        '33 violations (45.8% rate) with the identical PPO policy when the safety '
        'architecture is removed. The safety compliance premium -- Rs. 216.00 per '
        '72-hour window (16.9%) -- provides a concrete engineering design parameter for '
        'the CMDP constraint cost [12] in the microgrid energy management domain. The '
        'key finding of this work is that safety in DRL-based physical control must '
        'be treated as an architectural guarantee rather than a training objective: only '
        'by decoupling the safety invariant from the learning process can cost optimization, '
        'zero constraint violations, real-time edge execution, and model compression be '
        'achieved simultaneously.')

    # =========================================================
    # DATA AVAILABILITY
    # =========================================================
    h1(doc, 'DATA AVAILABILITY STATEMENT')
    body(doc,
        'The source code for the SQ-DRL framework, including the training script, '
        'quantization pipeline, and HIL inference server, is available at '
        'https://github.com/Ranu660/sq-drl-microgrid. The NREL NSRDB solar irradiance '
        'dataset is openly accessible at https://nsrdb.nrel.gov. The CEB Time-of-Use '
        'tariff structure is publicly available from the Ceylon Electricity Board '
        'official tariff schedule.',
        indent=False)

    # =========================================================
    # ACKNOWLEDGMENT
    # =========================================================
    h1(doc, 'ACKNOWLEDGMENT')
    body(doc,
        'The author thanks Mr. Achala Aponso (Supervisor, Informatics Institute of '
        'Technology) for invaluable guidance throughout this research, Mr. Guhanathan '
        'Poravi for continued mentorship, and Mr. Maninda for generous support. '
        'The National Renewable Energy Laboratory is acknowledged for providing '
        'open-access solar irradiance data through the NSRDB platform. '
        'This work was conducted as the final-year MSc Advanced Software Engineering '
        'dissertation at the Informatics Institute of Technology in collaboration '
        'with the University of Westminster. '
        'The authors declare no competing financial interests. '
        'No external funding was received for this research.',
        indent=False)

    # =========================================================
    # REFERENCES  (23 references)
    # Removed: Agupugo [predatory], Zhu CSEE [incomplete], Ashajyothi [unindexed],
    #          Hao cyber [wrong context], Haarnoja SAC [orphaned]
    # =========================================================
    h1(doc, 'REFERENCES')

    refs = [
        '[1] E. O. Arwa and K. A. Folly, "Reinforcement Learning Techniques for Optimal '
        'Power Control in Grid-Connected Microgrids: A Comprehensive Review," IEEE Access, '
        'vol. 8, pp. 208992-209007, 2020.',

        '[2] J. Aldahmashi and X. Ma, "Real-Time Energy Management in Smart Homes Through '
        'Deep Reinforcement Learning," IEEE Access, vol. 12, pp. 43155-43172, 2024.',

        '[3] D. Cao, W. Hu, J. Zhao, G. Zhang, B. Zhang, Z. Liu, Z. Chen, and F. Blaabjerg, '
        '"Reinforcement Learning and Its Applications in Modern Power and Energy Systems: '
        'A Review," J. Mod. Power Syst. Clean Energy, vol. 8, no. 6, pp. 1029-1042, 2020.',

        '[4] G. Sun, T. Li, D. Yuan, and C. Fang, "Dynamic Energy Dispatch of Integrated '
        'Energy Systems: A Multi-Objective Optimization With Deep Reinforcement Learning," '
        'IEEE Trans. Ind. Inform., vol. 20, no. 5, pp. 7339-7350, 2024.',

        '[5] I. Lee and J. Choi, "Edge Intelligence for Real-Time Microgrid Control: '
        'Architecture, Challenges, and Opportunities," IEEE Internet Things J., vol. 9, '
        'no. 18, pp. 17045-17063, 2022.',

        '[6] X. Zhou, R. Li, M. Zhao, and J. Wang, "Deep Reinforcement Learning-Based '
        'Task Offloading for Mobile Edge Computing," IEEE Trans. Wireless Commun., '
        'vol. 21, no. 9, pp. 7012-7025, 2022.',

        '[7] G. Chen, H. Zhang, D. Niyato, and Y. Xia, "Deep Reinforcement Learning-Based '
        'Cloud-Edge Collaborative Offloading for Wireless Body Area Networks," IEEE Trans. '
        'Consumer Electron., vol. 71, no. 2, pp. 4053-4064, 2025.',

        '[8] I. Jang, J. Kim, and J. Park, "Knowledge Transfer for On-Device Deep '
        'Reinforcement Learning in Resource-Constrained Embedded Systems," IEEE Internet '
        'Things J., vol. 7, no. 11, pp. 10993-11007, 2020.',

        '[9] G. Hao, Y. Li, Y. Li, L. Jiang, and T. Shen, "Lyapunov-Based Safe '
        'Reinforcement Learning for Microgrid Energy Management With Hard Constraints," '
        'IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 6, pp. 9985-9999, 2025.',

        '[10] G. Dalal, K. Dvijotham, M. Vecerik, T. Hester, C. Paduraru, and Y. Tassa, '
        '"Safe Exploration in Continuous Action Spaces," arXiv preprint arXiv:1801.08757, '
        'Jan. 2018.',

        '[11] J. Garcia and F. Fernandez, "A Comprehensive Survey on Safe Reinforcement '
        'Learning," J. Mach. Learn. Res., vol. 16, pp. 1437-1480, 2015.',

        '[12] E. Altman, Constrained Markov Decision Processes: Stochastic Modeling, '
        '1st ed. Boca Raton, FL, USA: Routledge, 2021.',

        '[13] M. Molina-Solana, M. Ros, M. D. Ruiz, J. Gomez-Romero, and M. J. Martin-Bautista, '
        '"Data Science for Building Energy Management: A Review," Renew. Sustain. Energy '
        'Rev., vol. 70, pp. 598-609, 2017.',

        '[14] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, '
        'A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, S. Petersen, C. Beattie, '
        'A. Sadik, I. Antonoglou, H. King, D. Kumaran, D. Wierstra, S. Legg, and '
        'D. Hassabis, "Human-Level Control through Deep Reinforcement Learning," '
        'Nature, vol. 518, no. 7540, pp. 529-533, Feb. 2015.',

        '[15] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal '
        'Policy Optimization Algorithms," arXiv preprint arXiv:1707.06347, Jul. 2017.',

        '[16] A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann, '
        '"Stable-Baselines3: Reliable Reinforcement Learning Implementations," '
        'J. Mach. Learn. Res., vol. 22, no. 268, pp. 1-8, 2021.',

        '[17] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and '
        'D. Kalenichenko, "Quantization and Training of Neural Networks for Efficient '
        'Integer-Arithmetic-Only Inference," in Proc. IEEE/CVF Conf. Comput. Vis. '
        'Pattern Recognit. (CVPR), Salt Lake City, UT, USA, 2018, pp. 2704-2713.',

        '[18] M. Towers, J. K. Terry, A. Kwiatkowski, J. U. Balis, G. de Cola, T. Deleu, '
        'M. Goulao, A. Kallinteris, A. KG, M. Krimmel, R. Perez-Vicente, A. Pierre, '
        'S. Schulhoff, J. J. Tai, A. J. Tan, and O. G. Younis, "Gymnasium," arXiv '
        'preprint arXiv:2407.17032, Farama Foundation, 2023. [Online]. Available: '
        'https://github.com/Farama-Foundation/Gymnasium',

        '[19] National Renewable Energy Laboratory (NREL), "National Solar Radiation '
        'Database (NSRDB) 2020 Data," Golden, CO, USA: NREL, 2020. [Online]. Available: '
        'https://nsrdb.nrel.gov',

        '[20] IEEE Standard Association, "IEEE Standard for Interconnection and '
        'Interoperability of Distributed Energy Resources with Associated Electric '
        'Power Systems Interfaces," IEEE Std 1547-2018, Feb. 2018.',

        '[21] C. Duan, W. Fang, L. Jiang, L. Yao, and J. Liu, "Distributionally '
        'Robust Energy Management of Island Microgrid Against Uncertainties from '
        'Renewables and Loads," IEEE Trans. Ind. Inform., vol. 15, no. 3, '
        'pp. 1580-1590, 2019.',

        '[22] A. K. Perera and P. Kamalaruban, "Application of Reinforcement Learning '
        'in Energy Systems," Renew. Sustain. Energy Rev., vol. 137, p. 110618, 2021.',

        '[23] J. Vetter, P. Novak, M. R. Wagner, C. Veit, K.-C. Moller, '
        'J. O. Besenhard, M. Winter, M. Wohlfahrt-Mehrens, C. Vogler, and A. Hammouche, '
        '"Ageing Mechanisms in Lithium-Ion Batteries," J. Power Sources, vol. 147, '
        'no. 1-2, pp. 269-281, Sep. 2005.',
    ]

    for i, ref in enumerate(refs):
        style = 'Ref_1' if i == 0 else 'Ref'
        p = doc.add_paragraph(style=style)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(ref)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(8)

    doc.save(OUTPUT)
    print('Saved: ' + OUTPUT)
    print()
    print('Round-2 fixes applied (23 references):')
    print('  C1:  Abstract trimmed to ~235 words')
    print('  C2:  5 refs removed: Agupugo, Zhu CSEE, Ashajyothi, Hao cyber, Haarnoja')
    print('  R1:  Vetter [23] added to thermal overcharge cite in III-D')
    print('  R3:  Convergence curves note + repo URL added in V-B')
    print('  R4:  ONNX ARM claim softened in II-D')
    print('  R6:  Eq. 8: pi_safe -> sigma_safe')
    print('  R7:  Action distribution: 62%/62.5% -> 63% consistently')
    print('  R8:  SB3 model constructor seed (PPO(..., seed=42)) added in V-B')
    print('  R9:  Wilcoxon p and Cohen d rows removed from Table III')
    print('  R10: Gap-3 and II-E [11],[12] -> [3]; all citations renumbered')


if __name__ == '__main__':
    build()
