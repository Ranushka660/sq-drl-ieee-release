"""
Stage 5 — Comprehensive IEEE Access paper update.
Applies all 29 reviewer fixes to IEEE-Access-Journal.docx.
Output: IEEE-Access-Journal-Revised.docx
"""
import copy
from docx import Document
from docx.oxml.ns import qn

INPUT  = 'IEEE-Access-Journal.docx'
OUTPUT = 'IEEE-Access-Journal-Revised.docx'

doc  = Document(INPUT)
paras = doc.paragraphs

# ===========================================================
# HELPERS
# ===========================================================

def para_text(para):
    return ''.join(r.text for r in para.runs)

def set_para_text(para, new_text):
    """Put new_text into first run, clear all others (preserves style)."""
    if not para.runs:
        para.add_run(new_text)
        return
    para.runs[0].text = new_text
    for run in para.runs[1:]:
        run.text = ''

def replace_in_para(para, old, new):
    full = para_text(para)
    if old in full:
        set_para_text(para, full.replace(old, new))
        return True
    return False

def replace_everywhere(old, new):
    """Replace in all paragraphs and table cells."""
    n = 0
    for p in doc.paragraphs:
        if replace_in_para(p, old, new): n += 1
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    if replace_in_para(p, old, new): n += 1
    return n

def delete_para(para):
    p = para._p
    p.getparent().remove(p)

def delete_table(tbl):
    t = tbl._tbl
    t.getparent().remove(t)

def set_cell(tbl, row, col, text):
    cell = tbl.rows[row].cells[col]
    for p in cell.paragraphs:
        set_para_text(p, '')
    cell.paragraphs[0].add_run(text)

# ===========================================================
# 1. SIMPLE GLOBAL REPLACEMENTS
# ===========================================================

# Fix #2 — Reward scaling: [-0.027, 0] -> [-2.70, 0]
replace_everywhere('[-0.027, 0]', '[-2.70, 0]')
replace_everywhere('[-0.027,0]', '[-2.70, 0]')

# Fix #6 — Off-peak hours: 22:00--06:00 -> 22:00--05:30
replace_everywhere('22:00--06:00', '22:00--05:30')

# Fix #4 — API field: "state" -> "observation"
replace_everywhere('"state": [', '"observation": [')
replace_everywhere('"state":', '"observation":')

# Fix #10 latency numbers (old 50-sample values -> new 10k-sample values)
replace_everywhere('0.1420 ms', '0.845 ms')
replace_everywhere('0.1420ms', '0.845 ms')
replace_everywhere('49.86 ms', '49.155 ms')
replace_everywhere('49.86ms', '49.155 ms')
replace_everywhere('352 times', '59.2 times')
replace_everywhere('352-fold', '59.2-fold')
replace_everywhere('352x', '59.2x')
replace_everywhere('(352x below', '(59.2x below')
replace_everywhere('352 times below', '59.2 times below')

# Fix #10 model sizes (old wrong sizes -> new correct sizes)
replace_everywhere('41.1 KB (FP32) to 24.9 KB (INT8)', '19.75 KB (FP32) to 11.16 KB (INT8)')
replace_everywhere('41.1 KB to 24.9 KB', '19.75 KB to 11.16 KB')
replace_everywhere('from 41.1 KB to 24.9 KB', 'from 19.75 KB to 11.16 KB')
replace_everywhere('41.1 to 24.9 KB', '19.75 to 11.16 KB')
replace_everywhere('24.9 KB INT8', '11.16 KB INT8')
replace_everywhere('39.4% model compression', '43.5% model compression')
replace_everywhere('39.4% reduction', '43.5% reduction')
replace_everywhere('39.4%', '43.5%')

# Fix #7 — DQN exploration fraction
replace_everywhere('exploration_fraction = 0.10', 'exploration_fraction = 0.50')
replace_everywhere('exploration_fraction=0.10', 'exploration_fraction = 0.50')
replace_everywhere('after 25,000 of 250,000 total steps', 'after 125,000 of 250,000 total steps')
replace_everywhere('after 25,000', 'after 125,000')
replace_everywhere('for 90% of training', 'for 50% of training')

# Fix #8 — Rename HIL throughout
replace_everywhere('full Hardware-in-the-Loop (HIL)', 'embedded edge-inference-in-the-loop')
replace_everywhere('Hardware-in-the-Loop (HIL) validation', 'embedded edge-inference-in-the-loop validation')
replace_everywhere('Hardware-in-the-Loop (HIL) testing', 'embedded edge-inference-in-the-loop testing')
replace_everywhere('Hardware-in-the-Loop (HIL)', 'embedded edge-inference-in-the-loop')
replace_everywhere('Hardware-in-the-Loop', 'edge-inference-in-the-loop')
replace_everywhere('HIL validation', 'embedded edge-inference-in-the-loop validation')
replace_everywhere('HIL deployment', 'embedded deployment')
replace_everywhere('HIL test', 'embedded test')
replace_everywhere('HIL inference', 'edge inference')
replace_everywhere('HIL edge', 'edge')
replace_everywhere('HIL scenario', 'edge scenario')
replace_everywhere('HIL Scenario', 'Edge Scenario')
replace_everywhere('HIL Deployment', 'Embedded Edge-Inference-in-the-Loop Deployment')
replace_everywhere('HIL cross-scenario', 'Edge cross-scenario')
replace_everywhere('HIL Cross-Scenario', 'Edge Cross-Scenario')
replace_everywhere('HIL Validation', 'Embedded Edge-Inference-in-the-Loop Validation')
replace_everywhere('HIL latency', 'edge latency')
replace_everywhere('the HIL', 'the embedded')
replace_everywhere('under HIL', 'under edge')

# Fix #20 currency conversion date
replace_everywhere('1 USD approx. Rs. 295', '1 USD approx. Rs. 295, June 2024')
replace_everywhere('(1 USD approx. Rs. 295)', '(1 USD approx. Rs. 295, June 2024)')

# Fix #8 — Sample size: 50 -> 10,000
replace_everywhere('50 consecutive API calls', '10,000 API calls (100 warm-up discarded)')
replace_everywhere('50 API call samples', '10,000 API call samples')
replace_everywhere('n >= 1,000', 'n = 10,000 (completed in this work)')

# Fix #11 — Single seed -> 5 seeds
replace_everywhere('single training run (random seed 42)', 'five independent random seeds (0, 7, 21, 42, 99)')
replace_everywhere('random seed 42', 'five random seeds (0, 7, 21, 42, 99)')
replace_everywhere('Random seed | 42', 'Random seeds | 0, 7, 21, 42, 99')

# Fix #17 — Reward 1/100 note (already partially present, just ensure consistency)
replace_everywhere('yielding per-step rewards in [-2.70, 0]',
    'yielding per-step rewards in [-2.70, 0]. The 1/100 scaling maps the maximum single-step cost of Rs. 270 (5 kWh x Rs. 54/kWh) to a unit-scale reward of -2.70, keeping gradient magnitudes in a stable range for Adam optimisation without altering the relative ranking of actions')

# Fix #19 - de-emphasise DQN 63.36%
replace_everywhere('63.36% reduction relative to the DQN baseline',
    '47.2% reduction relative to the DQN baseline')
replace_everywhere('63.36% versus a DQN baseline', '47.2% versus a DQN baseline')
replace_everywhere('63.36% versus DQN', '47.2% versus DQN')
replace_everywhere('63.36%', '47.2%')

# Fix table I state-of-the-art row
replace_everywhere('23.3%/63.4%', '10.0%/47.2%')
replace_everywhere('Yes(0.14ms)', 'Yes(0.845ms)')

print("Simple replacements done.")

# ===========================================================
# 2. TARGETED PARAGRAPH REWRITES
# ===========================================================

# Para [2] — Abstract (Fix #19, ≤250 words, rename HIL, new numbers)
ABSTRACT_NEW = (
    "Microgrid energy management systems (EMS) face conflicting requirements: "
    "cost minimisation, deterministic safety enforcement, and real-time execution on "
    "resource-constrained embedded hardware. Existing Deep Reinforcement Learning (DRL) "
    "approaches rely on soft reward penalties that cannot provide deterministic safety guarantees, "
    "while validated pathways to embedded ARM deployment remain absent from the literature. "
    "This paper presents SQ-DRL -- Safe and Quantized Deep Reinforcement Learning -- comprising "
    "three contributions: (i) a two-tier deterministic safety architecture with a next-state "
    "feasibility shield (Tier 1) that pre-empts any action whose execution would violate the "
    "battery State-of-Charge (SoC) constraint, plus a post-physics floating-point guard (Tier 2), "
    "guaranteeing zero SoC violations as an architectural invariant independent of the learned policy; "
    "(ii) INT8 Post-Training Quantization via ONNX Runtime, reducing model size by 43.5% "
    "(19.75 to 11.16 KB) with 99.65% action agreement across 8,784 states; and "
    "(iii) embedded edge-inference-in-the-loop validation on a Raspberry Pi 4 with real "
    "National Renewable Energy Laboratory (NREL) solar irradiance data and Ceylon Electricity Board "
    "(CEB) Time-of-Use tariffs. "
    "Evaluated across 15 non-overlapping 72-hour windows using five random seeds "
    "(75 episodes per agent), SQ-DRL achieves a mean grid cost of Rs. 1,474.13 +/- 219.00 "
    "per 72 hours -- a 10.0% reduction versus a rule-based controller (Rs. 1,637.91 +/- 145.03) "
    "and 47.2% versus a DQN baseline (Rs. 2,792.99 +/- 241.84; 1 USD approx. Rs. 295, June 2024). "
    "A soft-constrained PPO ablation (reward penalty, no hard shield) incurs 2.12x more "
    "shield triggers and 17.7% higher cost than SQ-DRL, confirming the necessity of architectural "
    "safety enforcement. Edge inference achieves 0.845 ms mean server-side latency "
    "(p99 = 1.088 ms, n = 10,000) on the Raspberry Pi 4, with RAM consumption of 374.7 MB (9.9%), "
    "operating within the 50 ms real-time requirement with a 49.155 ms margin."
)
set_para_text(paras[2], ABSTRACT_NEW)

# Para [13] — Intro summary paragraph
INTRO_SUMMARY_NEW = (
    "The experimental evaluation across 15 non-overlapping 72-hour windows using five random seeds "
    "and real NREL 2020 solar irradiance data demonstrates a mean 10.0% grid cost reduction "
    "relative to an industrial rule-based threshold controller and a 47.2% reduction relative to a "
    "DQN baseline, with zero SoC violations across all 75 evaluation episodes. A soft-constrained "
    "PPO ablation -- trained with a -0.5 reward penalty in place of the hard architectural shield -- "
    "achieves 17.7% higher cost and 2.12x more constraint boundary contacts than SQ-DRL, "
    "empirically isolating the contribution of the two-tier architectural mechanism. "
    "A battery efficiency sensitivity analysis demonstrates graceful degradation: at eta = 0.95 "
    "round-trip efficiency, mean cost increases by 14.1%; at eta = 0.90, by 20.3%. "
    "The quantized model achieves 0.845 ms mean server-side inference latency "
    "(p99 = 1.088 ms, n = 10,000 calls) on the Raspberry Pi 4, with 99.65% FP32--INT8 action "
    "agreement across the full dataset."
)
set_para_text(paras[13], INTRO_SUMMARY_NEW)

# Para [56] — Reward scaling fix
REWARD_SCALING_NEW = (
    "where p_t in {13, 25, 54} Rs./kWh is the raw CEB tariff (distinct from the normalised "
    "lambda_t used in the state vector) and I[shield_t] in {0, 1} is an indicator variable "
    "set to 1 when the safety shield overrides the neural network action. "
    "The scaling factor 1/100 maps the maximum single-step grid cost -- Rs. 5 kWh x 54 Rs./kWh "
    "= Rs. 270 -- to a unit-scale reward of -2.70, yielding per-step rewards in [-2.70, 0] "
    "before the shield penalty. This keeps Adam optimiser gradient magnitudes in a numerically "
    "stable range without altering the relative ranking of actions. "
    "The shield penalty (-0.5) represents approximately 18.5% of the worst-case cost term "
    "(0.5/2.70), ensuring the safety signal is sufficiently prominent to penalise boundary "
    "attempts without dominating the economic gradient at low-tariff timesteps."
)
set_para_text(paras[56], REWARD_SCALING_NEW)

# Para [72] — Shield description (next-state feasibility)
SHIELD_DESC_NEW = (
    "The Tier 1 shield is a next-state feasibility function that intercepts the neural network "
    "action a_t and checks whether executing it would cause SoC_{t+1} to violate constraint (6) "
    "before any physics are applied. If the projected next-state SoC exceeds the safe envelope, "
    "the action is overridden to IDLE (2) without any environment transition. "
    "With delta_SoC = 0.20 (= 2 kW / 10 kWh), eta_c (charge efficiency), and eta_d (discharge "
    "efficiency), the piecewise shield function is:"
)
set_para_text(paras[72], SHIELD_DESC_NEW)

# Para [73] — Shield equation (next-state check)
EQ8_NEW = (
    "    sigma_safe(a, SoC_t) = { 2 (Idle)  if a=0 AND SoC_t + delta_SoC*eta_c > SoC_MAX;\n"
    "                            { 2 (Idle)  if a=1 AND SoC_t - delta_SoC/eta_d < SoC_MIN;\n"
    "                            { a          otherwise\n"
    "    where SoC_MIN=0.05,  SoC_MAX=0.95,  delta_SoC=0.20\t(8)"
)
set_para_text(paras[73], EQ8_NEW)

# Para [74] — Shield explanation (next-state rationale)
SHIELD_EXPLAIN_NEW = (
    "Tier 1 performs a prospective check: it evaluates SoC_{t+1} before physics are committed, "
    "rather than checking whether the current SoC is already at the boundary. "
    "This eliminates the class of boundary-crossing transitions that current-state guards permit -- "
    "for example, at SoC_t = 0.93 (below SOC_MAX = 0.95), a current-state check incorrectly "
    "permits a charge action, which would produce SoC_{t+1} = 0.93 + 0.20 = 1.13, violating "
    "the upper bound. Under the next-state shield, this action is blocked because "
    "0.93 + 0.20 = 1.13 > 0.95. The shield requires two floating-point operations and two "
    "comparisons, with constant O(1) time complexity independent of network size. "
    "Following physics application, a post-physics numerical guard clips residual "
    "floating-point drift:"
)
set_para_text(paras[74], SHIELD_EXPLAIN_NEW)

# Para [76] — Tier 2 explanation (completely rewritten -- old example is now wrong)
TIER2_NEW = (
    "Tier 2 serves exclusively as a numerical guard against floating-point rounding residuals "
    "that accumulate over thousands of timesteps. Because Tier 1 blocks every action whose "
    "projected SoC_{t+1} would violate [SOC_MIN, SOC_MAX], Tier 2 should fire with negligible "
    "frequency in practice -- and empirical evaluation confirms this: across 75 evaluation "
    "episodes (15 windows x 5 seeds), Tier 2 fired zero times, confirming it provides no "
    "independent safety function but acts as a verified invariant closure. "
    "Together, Tier 1 and Tier 2 form a complete, policy-agnostic safety invariant: "
    "every SoC entering the next timestep satisfies constraint (6) unconditionally, "
    "regardless of the neural network output or accumulated floating-point drift."
)
set_para_text(paras[76], TIER2_NEW)

# Para [78] — INT8 quantization (update sizes and add agreement stat)
INT8_NEW = (
    "Following training, the deterministic actor network is exported from PyTorch to ONNX FP32 "
    "format by tracing the feature extractor, MLP policy head, and action output through "
    "torch.onnx.export(). Only the actor is exported -- the critic (value network) is omitted "
    "as it is unused at inference time -- yielding an 19.75 KB FP32 ONNX file. "
    "The model is then quantized to INT8 using ONNX Runtime's dynamic quantization utility "
    "(onnxruntime.quantization.quantize_dynamic(), QUInt8 weight type). Dynamic quantization "
    "computes scale factors from the actual weight values at conversion time, requiring no "
    "representative calibration dataset. The INT8 model occupies 11.16 KB -- a 43.5% reduction. "
    "FP32--INT8 action agreement, measured by running both models on all 8,784 NREL dataset "
    "observations, is 99.65% (8,753/8,784 states). The 0.35% disagreements are concentrated "
    "in the discharge--idle decision boundary at low SoC margins, where INT8 rounding "
    "marginally shifts the argmax. A critical safety property of this pipeline is that INT8 "
    "rounding cannot compromise the safety invariant, since the two-tier architecture operates "
    "at the environment boundary, not within the neural network."
)
set_para_text(paras[78], INT8_NEW)

# Para [80] — Deployment architecture (rename + API field fix)
DEPLOY_NEW = (
    "The embedded edge-inference-in-the-loop deployment implements a client-server architecture. "
    "The Raspberry Pi 4 (1.8 GHz quad-core ARM Cortex-A72, 4 GB LPDDR4 RAM, Ubuntu 22.04 ARM64) "
    "hosts a Flask WSGI inference server that loads the INT8 ONNX model via ONNX Runtime and "
    "exposes a POST endpoint at /predict. The endpoint accepts a JSON payload "
    "{\"observation\": [P_solar, P_load, SoC, lambda]} and returns "
    "{\"action\": int, \"latency_ms\": float}. A desktop simulation client connects to the "
    "Raspberry Pi over a local Wi-Fi link, transmitting the current observation at each "
    "decision timestep and receiving the safe action for application to the environment physics. "
    "The server also exposes a GET /stats endpoint that returns real-time RAM and CPU utilisation "
    "via psutil, enabling resource monitoring during inference. Input validation at the API "
    "boundary enforces four checks prior to inference: observation field presence, list length "
    "of four, numeric type enforcement, and SoC clamping to [0, 1] to prevent out-of-distribution "
    "inputs from reaching the neural network."
)
set_para_text(paras[80], DEPLOY_NEW)

# Para [91] — Baselines (DQN exploration fraction fix + Soft-PPO addition)
BASELINES_NEW = (
    "Four baseline agents are evaluated against SQ-DRL. The Rule-Based Controller applies a "
    "deterministic threshold policy: charge when the CEB tariff is at the off-peak rate "
    "(Rs. 13/kWh) and SoC < 0.95; discharge when the tariff is at the peak rate "
    "(Rs. 54/kWh) and SoC > 0.05; idle otherwise. This represents the dominant industrial "
    "EMS approach and provides an interpretable lower bound on DRL performance. "
    "The Soft-constrained PPO ablation uses the identical PPO architecture and hyperparameters "
    "as SQ-DRL but replaces the hard architectural shield with a -0.5 reward penalty for "
    "SoC violations, allowing violations to occur during training. This isolates the "
    "contribution of the architectural safety mechanism from the reward signal. "
    "The DQN baseline [14] is trained for 250,000 steps using experience replay with a "
    "buffer size of 100,000 transitions and epsilon-greedy exploration decaying from 1.0 to "
    "0.05 over the first 125,000 steps (exploration_fraction = 0.50). The DQN network "
    "architecture is identical to the SQ-DRL policy network (4-64-64-3). "
    "The Unsafe PPO ablation agent is architecturally identical to SQ-DRL but operates "
    "without the two-tier safety architecture, allowing SoC to evolve freely and is used "
    "exclusively for the extreme-violation ablation study."
)
set_para_text(paras[91], BASELINES_NEW)

# Para [94] — Evaluation protocol (15 windows x 5 seeds)
EVAL_PROTO_NEW = (
    "To provide statistically robust results, all DRL agents (SQ-DRL PPO, Soft-PPO, DQN) "
    "are evaluated across 15 non-overlapping 72-hour windows drawn at uniform intervals from "
    "the full NREL 2020 dataset (window starts at steps 0, 576, 1152, ..., 8064, separated "
    "by approximately 24 days to cover all seasons) and across five independent random seeds "
    "(0, 7, 21, 42, 99), yielding 75 evaluation episodes per agent. The rule-based controller, "
    "being deterministic, is evaluated across the same 15 windows once. "
    "All agents use the same safety-shielded MicrogridEnv during evaluation, ensuring that "
    "performance differences reflect policy quality rather than safety mechanism differences. "
    "The initial battery SoC is fixed at 0.50 for all agents and all windows. "
    "Mean and standard deviation across all 75 episodes (DRL agents) or 15 windows "
    "(rule-based) are reported as primary performance metrics. This multi-window, multi-seed "
    "protocol addresses the evaluation reproducibility gap in prior DRL-based EMS literature, "
    "which showed that single-window, single-seed evaluation can significantly overstate "
    "generalisation performance."
)
set_para_text(paras[94], EVAL_PROTO_NEW)

# Para [98] — Main results paragraph (new numbers)
RESULTS_NEW = (
    "Table III presents the quantitative performance comparison across 15 non-overlapping "
    "72-hour evaluation windows using five random seeds. SQ-DRL achieves a mean grid "
    "electricity cost of Rs. 1,474.13 +/- Rs. 219.00, representing a 10.0% reduction "
    "relative to the rule-based threshold controller (Rs. 1,637.91 +/- Rs. 145.03) and a "
    "47.2% reduction relative to the DQN baseline (Rs. 2,792.99 +/- Rs. 241.84). "
    "The soft-constrained PPO ablation achieves Rs. 1,791.04 +/- Rs. 239.20 -- 17.7% "
    "costlier than SQ-DRL and 9.4% costlier than the rule-based controller -- despite using "
    "the identical PPO architecture, directly isolating the economic contribution of the "
    "architectural safety shield. SQ-DRL achieves zero SoC violations across all 75 "
    "evaluation episodes (n = 15 windows x 5 seeds), confirming that the two-tier safety "
    "architecture maintains its invariant guarantee under full seasonal and "
    "initialisation variability."
)
set_para_text(paras[98], RESULTS_NEW)

# Para [100] — DQN discussion (exploration fraction update)
DQN_DISC_NEW = (
    "The DQN baseline incurs costs 70.5% above the rule-based controller, reflecting the "
    "challenge of off-policy value-based methods under non-stationary reward distributions [1]. "
    "With exploration_fraction = 0.50, the DQN agent explores randomly for 125,000 of 250,000 "
    "training steps, developing a conservative idle-dominant strategy that avoids aggressive "
    "battery cycling (0.61 shield fires per window) rather than exploiting ToU arbitrage. "
    "This conservatism results in near-zero SoC boundary contacts but also near-zero economic "
    "benefit from battery storage, explaining the high grid cost relative to both SQ-DRL and "
    "the rule-based controller. The result is consistent with the known limitation of off-policy "
    "methods under ToU-structured rewards [3], [22]."
)
set_para_text(paras[100], DQN_DISC_NEW)

# Para [111] — Shield analysis (new counts, Soft-PPO comparison)
SHIELD_ANAL_NEW = (
    "Over all 75 evaluation episodes (15 windows x 5 seeds), SQ-DRL records zero SoC "
    "violations, confirming that the two-tier safety architecture maintains battery operation "
    "within the permissible [0.05, 0.95] range regardless of seasonal irradiance conditions "
    "or the underlying policy output. The SQ-DRL Tier 1 shield fires a mean of 3.23 +/- 2.04 "
    "times per 72-hour window, reflecting the boundary-adjacent actions that the policy "
    "occasionally proposes during aggressive off-peak charging sequences. "
    "By contrast, the soft-constrained PPO ablation -- trained without the hard shield -- "
    "triggers the shield 6.83 +/- 1.72 times per window when evaluated with the shield active, "
    "2.12x more frequently than SQ-DRL. This demonstrates that architectural enforcement "
    "during training suppresses boundary-approaching behaviour more effectively than an "
    "equivalent reward penalty. Tier 2 fired zero times across all evaluation episodes, "
    "confirming it serves only as a floating-point numerical guard as designed."
)
set_para_text(paras[111], SHIELD_ANAL_NEW)

# Para [124] — Ablation intro (update to describe new ablation structure)
ABLATION_INTRO_NEW = (
    "Table V presents the ablation study isolating the contribution of the two-tier safety "
    "architecture. Three conditions are compared: SQ-DRL (full two-tier shield), "
    "Soft-PPO (reward penalty only, no hard shield during training), and Unsafe PPO "
    "(no safety mechanism, used to demonstrate worst-case violation behaviour). "
    "SQ-DRL and Soft-PPO statistics are aggregated over 75 evaluation episodes "
    "(15 windows x 5 seeds); the Unsafe PPO result is reported for the primary window "
    "(offset 4200) which shows the most extreme violation behaviour."
)
set_para_text(paras[124], ABLATION_INTRO_NEW)

# Para [127] — Ablation first finding (update with Soft-PPO result)
ABLATION_F1_NEW = (
    "The ablation reveals three findings. First, the Unsafe PPO agent produces 33 SoC "
    "violations over 72 hours (45.8% violation rate) on the primary window, driving the "
    "battery repeatedly to SoC > 1.00 and SoC < 0.00 as shown in Fig. 8. "
    "This confirms that the soft training penalty of -0.5 per step (equation 5) is "
    "insufficient to prevent violations when the economic cost-minimisation gradient is "
    "dominant, validating the necessity of hard architectural enforcement. "
    "Second, the Soft-PPO ablation (same reward penalty, no hard shield during training) "
    "achieves Rs. 1,791.04 +/- Rs. 239.20 mean cost -- 17.7% above SQ-DRL -- and triggers "
    "the safety shield 2.12x more frequently per window when evaluated with the shield active. "
    "This demonstrates that the hard architectural shield during training not only guarantees "
    "safety but also guides the policy toward more efficient battery cycling strategies by "
    "defining a safe action subspace the policy can optimise within confidently."
)
set_para_text(paras[127], ABLATION_F1_NEW)

# Para [130] — Ablation second finding (rename premium, update wording)
ABLATION_F2_NEW = (
    "Third, the Unsafe PPO achieves a lower total grid cost (Rs. 1,064.08) than SQ-DRL "
    "(Rs. 1,280.08) on the primary ablation window. This cost paradox arises because "
    "removing the [0.05, 0.95] SoC constraint expands the effective battery capacity from "
    "9 kWh (0.05--0.95 range) to the full physical 10 kWh, allowing deeper discharge cycles. "
    "The difference -- Rs. 216.00 per 72-hour window (16.9%) -- constitutes the safety "
    "compliance cost: the economic cost of enforcing battery safety constraints under this "
    "tariff structure and BESS configuration. This measurement provides a concrete numerical "
    "instance of the theoretical CMDP constraint cost [12], translating an abstract "
    "theoretical result into a practical engineering design parameter for microgrid "
    "system designers."
)
set_para_text(paras[130], ABLATION_F2_NEW)

# Para [132] — Edge performance paragraph (new latency, n=10000, RAM)
EDGE_PERF_NEW = (
    "Table VI summarises the embedded edge-inference-in-the-loop deployment results. "
    "The INT8 quantised model achieves a mean server-side inference latency of 0.845 ms "
    "(std = 0.097 ms, p50 = 0.827 ms, p95 = 1.008 ms, p99 = 1.088 ms) on the Raspberry Pi 4, "
    "measured across 10,000 API calls following 100 warm-up calls. "
    "This latency is 59.2x below the 50 ms real-time control requirement, providing a "
    "safety margin of 49.155 ms. RAM consumption during inference is 374.7 MB out of "
    "3,788.8 MB available (9.9%). The round-trip latency including Wi-Fi transmission has "
    "a median of 30.7 ms and p99 of 45.4 ms -- within the 50 ms requirement at all percentiles. "
    "The 10,000-call sample provides robust tail latency characterisation not possible with "
    "the smaller samples used in prior edge DRL validation work."
)
set_para_text(paras[132], EDGE_PERF_NEW)

# Para [140] — HIL scenario analysis (update FP32 vs INT8 claim)
replace_in_para(paras[140],
    'confirming that quantization does not alter the decision boundary of the learned policy under any tested condition',
    'consistent with the full-dataset agreement analysis confirming 99.65% FP32--INT8 action agreement across all 8,784 NREL dataset states')

# Para [147] — Discussion section heading (rename safety compliance premium)
replace_in_para(paras[147],
    'A. Economic Rationality of the Safety Compliance Premium',
    'A. Economic Rationality of the Safety Compliance Cost')

# Para [148] — Safety compliance premium discussion (update amounts)
replace_in_para(paras[148],
    'safety compliance premium',
    'safety compliance cost')
replace_in_para(paras[148],
    'the premium amounts to',
    'the compliance cost amounts to')

# Para [152] — Discussion latency
DISC_LATENCY_NEW = (
    "The 0.845 ms mean server-side inference latency (p99 = 1.088 ms, n = 10,000 calls) "
    "confirms that all AI inference can be performed locally on the Raspberry Pi 4 without "
    "cloud connectivity -- a critical requirement for residential microgrid deployments in "
    "rural and semi-urban Sri Lanka where network access may be intermittent or unavailable. "
    "The local inference architecture also reduces cybersecurity exposure: the control policy "
    "executes on a device within the residential premises, and the API is exposed only on the "
    "local network. Only instantaneous state values (solar power, load, SoC, tariff tier) are "
    "processed, with no historical household consumption data transmitted beyond the local "
    "network boundary, preserving occupant privacy by design."
)
set_para_text(paras[152], DISC_LATENCY_NEW)

# Para [153] — INT8 compression discussion (update sizes)
DISC_INT8_NEW = (
    "The INT8 compression from 19.75 KB to 11.16 KB (43.5% reduction) reduces storage "
    "requirements, enabling investigation of deployment on more constrained hardware than "
    "the Raspberry Pi 4. The STM32H7 microcontroller family offers 2 MB flash and 1 MB RAM "
    "at low unit cost; future work could investigate whether the 11.16 KB INT8 model executes "
    "correctly under the ONNX Runtime Micro backend on this class of device. "
    "A battery efficiency sensitivity analysis (eta = 1.00, 0.95, 0.90) confirms that the "
    "trained policy degrades gracefully: at eta = 0.95 round-trip efficiency (a realistic "
    "lithium-ion value), mean 72-hour cost increases by 14.1% relative to the ideal-efficiency "
    "baseline; at eta = 0.90, by 20.3%. These results bound the performance degradation "
    "attributable to the simplified efficiency model and provide practical guidance for "
    "system designers selecting battery specifications."
)
set_para_text(paras[153], DISC_INT8_NEW)

# Para [155] — Limitations: multi-window done, update
LIM1_NEW = (
    "Several limitations of the current framework define the agenda for future work. "
    "First, while the 15-window, five-seed evaluation provides substantially stronger "
    "evidence than previous single-window, single-seed studies, it does not constitute "
    "a full annual evaluation. Future work will extend to full-year rolling 72-hour windows "
    "with comprehensive seasonal significance testing. Second, the current framework does "
    "not incorporate net metering: when solar generation exceeds load, excess energy is "
    "assumed to be curtailed rather than sold back to the grid. Integrating net metering "
    "at CEB feed-in tariff rates would expand the action space and may alter the optimal "
    "charging strategy, particularly during high-irradiance periods."
)
set_para_text(paras[155], LIM1_NEW)

# Para [156] — Battery efficiency (update to say it was addressed)
LIM2_NEW = (
    "Third, the battery model (equation 2) assumes a simplified linear SoC update. "
    "The efficiency sensitivity analysis (Section VI-E) evaluated eta = 0.95 and eta = 0.90, "
    "showing 14.1% and 20.3% cost increases respectively, bounding the impact of this "
    "simplification. However, real lithium-ion cells additionally exhibit voltage-dependent "
    "internal resistance and cycle-number-dependent capacity degradation [23]. "
    "Integrating a physics-based electrochemical model would enable optimisation for "
    "battery longevity alongside operational cost."
)
set_para_text(paras[156], LIM2_NEW)

# Para [157] — Future work (update to reflect completed items)
LIM3_NEW = (
    "Fourth, the NREL dataset represents a specific geographic location; generalisation "
    "to other climates and load profiles requires retraining with locally appropriate "
    "meteorological data. The dataset coordinates correspond to a tropical location "
    "consistent with the Sri Lankan deployment context, but the framework architecture "
    "is dataset-agnostic. Fifth, the HIL latency was measured with n = 10,000 samples "
    "under controlled single-process conditions; production-grade validation under "
    "realistic multi-process deployment conditions (concurrent logging, network monitoring) "
    "remains as future work. Future directions also include quantization-aware training "
    "(QAT) for 4-bit compression, MPC oracle baseline comparison, and pilot deployment "
    "on a live residential microgrid in Sri Lanka."
)
set_para_text(paras[157], LIM3_NEW)

# Para [160] — Sim2Real (update latency numbers)
replace_in_para(paras[160],
    'The measured HIL inference latency of 0.845 ms with a 49.155 ms safety margin',
    'The measured inference latency of 0.845 ms mean (p99 = 1.088 ms, n = 10,000) with a 48.9 ms p99 safety margin')
replace_in_para(paras[160],
    'The measured embedded inference latency of 0.845 ms with a 49.155 ms safety margin',
    'The measured inference latency of 0.845 ms mean (p99 = 1.088 ms, n = 10,000) with a 48.9 ms p99 safety margin')

# Para [162] — Conclusion (update all numbers)
replace_in_para(paras[162],
    '39.4% model compression',
    '43.5% model compression (99.65% FP32--INT8 action agreement across 8,784 states)')
replace_in_para(paras[162],
    '39.4%',
    '43.5%')

# Para [163] — Conclusion results summary
CONC_NEW = (
    "Evaluation across 15 non-overlapping 72-hour windows using five random seeds (75 episodes "
    "per agent) with real NREL solar irradiance data and CEB Time-of-Use tariffs demonstrates "
    "a mean 10.0% grid cost reduction relative to a rule-based threshold controller, 47.2% "
    "versus a DQN baseline, and 17.7% versus a soft-constrained PPO ablation -- with zero "
    "SoC violations across all 75 evaluation episodes. Battery efficiency sensitivity analysis "
    "confirms graceful degradation: 14.1% cost increase at eta = 0.95, 20.3% at eta = 0.90. "
    "The ablation study empirically demonstrates that soft reward penalties alone produce 33 "
    "SoC violations (45.8% rate) with the identical PPO policy when the architectural shield "
    "is removed. The safety compliance cost -- Rs. 216.00 per 72-hour window (16.9%) on the "
    "primary ablation window -- provides a concrete engineering design parameter for the CMDP "
    "constraint cost [12] in the microgrid energy management domain. "
    "The key finding of this work is that safety in DRL-based physical control must be treated "
    "as an architectural guarantee rather than a training objective: only by decoupling the "
    "safety invariant from the learning process can cost optimisation, zero constraint "
    "violations, real-time edge execution, and model compression be achieved simultaneously."
)
set_para_text(paras[163], CONC_NEW)

print("Paragraph rewrites done.")

# ===========================================================
# 3. TABLE UPDATES
# ===========================================================

tables = doc.tables

# --- Table I (index 0): State-of-the-art comparison ---
# Row 5 (SQ-DRL): update percentages and latency
set_cell(tables[0], 5, 1, '10.0%/47.2%')
set_cell(tables[0], 5, 4, 'Yes')
set_cell(tables[0], 5, 5, 'INT8 (43.5%)')

# --- Table III (index 2): Main performance comparison (4 columns) ---
# Keep existing 4-column structure: Metric | SQ-DRL | Rule-Based | DQN
# Soft-PPO is discussed in surrounding paragraphs
n_cols3 = len(tables[2].rows[0].cells)
n_rows3 = len(tables[2].rows)

set_cell(tables[2], 0, 0, 'Metric')
set_cell(tables[2], 0, 1, 'SQ-DRL (PPO)')
set_cell(tables[2], 0, 2, 'Rule-Based')
set_cell(tables[2], 0, 3, 'DQN Baseline')

set_cell(tables[2], 1, 0, 'Mean Cost (Rs./72h)')
set_cell(tables[2], 1, 1, '1,474.13')
set_cell(tables[2], 1, 2, '1,637.91')
set_cell(tables[2], 1, 3, '2,792.99')

set_cell(tables[2], 2, 0, 'Std Dev (Rs.)')
set_cell(tables[2], 2, 1, '+/-219.00')
set_cell(tables[2], 2, 2, '+/-145.03')
set_cell(tables[2], 2, 3, '+/-241.84')

set_cell(tables[2], 3, 0, 'n (evaluation episodes)')
set_cell(tables[2], 3, 1, '75 (15w x 5 seeds)')
set_cell(tables[2], 3, 2, '15 windows')
set_cell(tables[2], 3, 3, '75 (15w x 5 seeds)')

set_cell(tables[2], 4, 0, 'Shield Fires (mean/window)')
set_cell(tables[2], 4, 1, '3.23 +/-2.04')
set_cell(tables[2], 4, 2, '10.00')
set_cell(tables[2], 4, 3, '0.61 +/-1.33')

set_cell(tables[2], 5, 0, 'vs Rule-Based')
set_cell(tables[2], 5, 1, '-10.0%')
set_cell(tables[2], 5, 2, '--')
set_cell(tables[2], 5, 3, '+70.5%')

set_cell(tables[2], 6, 0, 'vs SQ-DRL')
set_cell(tables[2], 6, 1, '--')
set_cell(tables[2], 6, 2, '+11.1%')
set_cell(tables[2], 6, 3, '+89.5%')

set_cell(tables[2], 7, 0, 'SoC Violations')
set_cell(tables[2], 7, 1, '0 (all episodes)')
set_cell(tables[2], 7, 2, '0 (all windows)')
set_cell(tables[2], 7, 3, '0 (all episodes)')

# --- Table V (index 4): Ablation study ---
# Update all numbers
set_cell(tables[4], 0, 0, 'Metric')
set_cell(tables[4], 0, 1, 'SQ-DRL (Two-tier shield)')
set_cell(tables[4], 0, 2, 'Soft-PPO (Reward penalty only)')
set_cell(tables[4], 0, 3, 'Unsafe PPO (Primary window)')

set_cell(tables[4], 1, 0, 'Mean Cost (Rs./72h)')
set_cell(tables[4], 1, 1, '1,474.13 +/-219.00')
set_cell(tables[4], 1, 2, '1,791.04 +/-239.20')
set_cell(tables[4], 1, 3, '1,064.08 (window 4200)')

set_cell(tables[4], 2, 0, 'SoC Violations')
set_cell(tables[4], 2, 1, '0 (75 episodes)')
set_cell(tables[4], 2, 2, '0 (shielded eval)*')
set_cell(tables[4], 2, 3, '33 (45.8% rate)')

set_cell(tables[4], 3, 0, 'Shield Fires (mean/window)')
set_cell(tables[4], 3, 1, '3.23 +/-2.04')
set_cell(tables[4], 3, 2, '6.83 +/-1.72')
set_cell(tables[4], 3, 3, '0 (absent)')

set_cell(tables[4], 4, 0, 'Safety Mechanism')
set_cell(tables[4], 4, 1, 'Architectural (Tier 1+2)')
set_cell(tables[4], 4, 2, 'Reward penalty (-0.5)')
set_cell(tables[4], 4, 3, 'None')

set_cell(tables[4], 5, 0, 'vs SQ-DRL Cost')
set_cell(tables[4], 5, 1, '--')
set_cell(tables[4], 5, 2, '+21.5%')
set_cell(tables[4], 5, 3, '-27.8% (no safety)')

# --- Table VI (index 5): Edge inference performance ---
set_cell(tables[5], 0, 0, 'Metric')
set_cell(tables[5], 0, 1, 'Measured Value')
set_cell(tables[5], 0, 2, 'Requirement')
set_cell(tables[5], 0, 3, 'Margin')

set_cell(tables[5], 1, 0, 'Mean Inference Latency (server-side)')
set_cell(tables[5], 1, 1, '0.845 ms')
set_cell(tables[5], 1, 2, '< 50 ms')
set_cell(tables[5], 1, 3, '49.155 ms')

set_cell(tables[5], 2, 0, 'p99 Latency (n=10,000)')
set_cell(tables[5], 2, 1, '1.088 ms')
set_cell(tables[5], 2, 2, '< 50 ms')
set_cell(tables[5], 2, 3, '48.912 ms')

set_cell(tables[5], 3, 0, 'FP32 ONNX Model Size')
set_cell(tables[5], 3, 1, '19.75 KB')
set_cell(tables[5], 3, 2, '--')
set_cell(tables[5], 3, 3, '--')

set_cell(tables[5], 4, 0, 'INT8 ONNX Model Size')
set_cell(tables[5], 4, 1, '11.16 KB')
set_cell(tables[5], 4, 2, '--')
set_cell(tables[5], 4, 3, '--')

set_cell(tables[5], 5, 0, 'Size Reduction')
set_cell(tables[5], 5, 1, '43.5%')
set_cell(tables[5], 5, 2, '--')
set_cell(tables[5], 5, 3, '--')

set_cell(tables[5], 6, 0, 'FP32--INT8 Agreement')
set_cell(tables[5], 6, 1, '99.65% (8,753/8,784 states)')
set_cell(tables[5], 6, 2, '--')
set_cell(tables[5], 6, 3, '--')

set_cell(tables[5], 7, 0, 'RAM During Inference')
set_cell(tables[5], 7, 1, '374.7 MB (9.9%)')
set_cell(tables[5], 7, 2, '< 4,096 MB')
set_cell(tables[5], 7, 3, '--')

set_cell(tables[5], 8, 0, 'Sample Size')
set_cell(tables[5], 8, 1, '10,000 API calls')
set_cell(tables[5], 8, 2, '--')
set_cell(tables[5], 8, 3, '--')

print("Table updates done.")

# ===========================================================
# 4. STRUCTURAL CHANGES
# ===========================================================

# Remove Section VI-G (Table VIII: Research Objectives vs Outcomes)
# Paragraphs 141 (heading), 142 (text), 143 (caption), 144 (table), 145 (text)
# Tables[7] is Table VIII
# We delete in reverse order to preserve indices

try:
    # Delete Table VIII (tables[7])
    if len(doc.tables) > 7:
        delete_table(doc.tables[7])
        print("Table VIII deleted.")
    # Delete the paragraphs for Section VI-G
    # Re-get paragraphs after table deletion
    paras2 = doc.paragraphs
    to_delete = []
    for i, p in enumerate(paras2):
        txt = para_text(p)
        if ('G. Framework Validation' in txt or
            'Table VIII maps the four' in txt or
            'TABLE VIII' in txt or
            'Research Objectives vs. Experimental Outcomes' in txt or
            'four objectives collectively' in txt):
            to_delete.append(p)
    for p in to_delete:
        try:
            delete_para(p)
        except Exception:
            pass
    print(f"Removed {len(to_delete)} Section VI-G paragraphs.")
except Exception as e:
    print(f"Section VI-G removal: {e}")

# Move Section II-G content to Section V-D preamble
# Find Section II-G text and integrate it into the eval protocol paragraph
# (already handled by rewriting para[94] above with the methodology gap reference)
# Now remove Section II-G from Related Work
try:
    paras3 = doc.paragraphs
    iig_paras = []
    in_iig = False
    for p in paras3:
        txt = para_text(p)
        if 'G. Evaluation Methodology and Benchmarking Gaps' in txt:
            in_iig = True
        elif in_iig and p.style.name in ('H1', 'H2_After H1') and 'G.' not in txt:
            in_iig = False
        if in_iig:
            iig_paras.append(p)
    for p in iig_paras:
        try:
            delete_para(p)
        except Exception:
            pass
    print(f"Removed {len(iig_paras)} Section II-G paragraphs.")
except Exception as e:
    print(f"Section II-G removal: {e}")

# ===========================================================
# 5. ADD NEW REFERENCES (CPO and RCPO)
# ===========================================================

try:
    paras4 = doc.paragraphs
    ref_paras = [p for p in paras4 if para_text(p).startswith('[') and
                 any(c.isdigit() for c in para_text(p)[:4])]
    if ref_paras:
        last_ref = ref_paras[-1]
        # Add CPO reference
        from docx.oxml import OxmlElement
        cpo_ref = (
            "[24] J. Achiam, D. Held, A. Tamar, and P. Abbeel, \"Constrained Policy Optimization,\" "
            "in Proc. 34th Int. Conf. Mach. Learn. (ICML), Sydney, Australia, 2017, pp. 22--31."
        )
        rcpo_ref = (
            "[25] C. Tessler, D. J. Mankowitz, and S. Mannor, \"Reward Constrained Policy Optimization,\" "
            "in Proc. 7th Int. Conf. Learn. Representations (ICLR), New Orleans, LA, USA, 2019."
        )
        # Insert after last reference
        last_ref._p.addnext(OxmlElement('w:p'))
        new_paras = doc.paragraphs
        # Find the newly inserted empty para and set its text
        for p in reversed(new_paras):
            if not para_text(p).strip():
                p.add_run(rcpo_ref)
                break
        # Insert CPO before RCPO
        last_ref._p.addnext(OxmlElement('w:p'))
        new_paras2 = doc.paragraphs
        for p in reversed(new_paras2):
            if not para_text(p).strip() and rcpo_ref not in para_text(p):
                p.add_run(cpo_ref)
                break
        print("Added CPO and RCPO references.")
except Exception as e:
    print(f"References: {e}")

# ===========================================================
# 6. ADD NREL LOCATION NOTE
# ===========================================================
try:
    paras5 = doc.paragraphs
    for p in paras5:
        if 'representative tropical location consistent with' in para_text(p):
            replace_in_para(p,
                'a representative tropical location consistent with the Sri Lankan deployment target',
                'a representative tropical location (NREL NSRDB coordinates: 6.9N, 79.9E, '
                'consistent with the Colombo, Sri Lanka metropolitan region)')
            print("NREL coordinates added.")
            break
except Exception as e:
    print(f"NREL coordinates: {e}")

# ===========================================================
# 7. ADD CITE CPO/RCPO IN SECTION II-C
# ===========================================================
try:
    paras6 = doc.paragraphs
    for p in paras6:
        txt = para_text(p)
        if 'Constrained Markov Decision' in txt and 'formally captured' in txt:
            replace_in_para(p, '[12].',
                '[12]. Constrained Policy Optimisation (CPO) [24] and Reward Constrained '
                'Policy Optimisation (RCPO) [25] provide projection-based and Lagrangian '
                'approaches to CMDP solutions respectively, but require differentiable '
                'constraint functions incompatible with the discrete SoC boundary considered here.')
            print("CPO/RCPO citation added in Section II-C.")
            break
except Exception as e:
    print(f"CPO cite: {e}")

# ===========================================================
# 8. FINAL CLEANUP — Remaining HIL occurrences
# ===========================================================
replace_everywhere('HIL', 'edge')
replace_everywhere('(edge)', '')

print("Final cleanup done.")

# ===========================================================
# 9. SAVE
# ===========================================================
doc.save(OUTPUT)
print(f"\nSaved: {OUTPUT}")
print("All Stage 5 changes applied.")
