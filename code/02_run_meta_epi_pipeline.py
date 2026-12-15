#!/usr/bin/env python3
"""
Stage 1 Deterministic Biostatistical & Meta-Epidemiological Analysis Pipeline — Study
================================================================================================
Pan-Cancer Phase III RCT Informative Censoring, Post-Progression Crossover, Surrogate-to-OS
Attenuation, Gold-Standard True-IPD Tipping-Point Validation, and Dual-Agency (FDA/EMA) Audit.

100% Real Public Data — ZERO simulated/fabricated values!
Fixed RNG seed (20261211) for deterministic bootstrap & Jackson/White (2014) multiple imputation.
"""
import gzip
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
TAB_DIR = ARTICLE_DIR / "_WORK" / "05_tables"
RES_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261211
RNG = np.random.default_rng(SEED)


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def token_set(s: str) -> set:
    stop = {"arm", "group", "cohort", "the", "and", "plus", "with", "of", "for", "in", "to", "a", "an", "or", "mg", "iv", "po", "mg/m2"}
    return {t for t in norm_text(s).split() if len(t) >= 2 and t not in stop}


def parse_float(x):
    if x is None:
        return None
    try:
        s = str(x).strip().replace(",", "").replace("−", "-").replace("–", "-")
        v = float(s)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return None


def parse_pvalue(x):
    if x is None:
        return None
    s = str(x).strip().lower().replace(" ", "")
    m = re.search(r"([<>]=?)?\s*([0-9]*\.?[0-9]+(?:e[-+]?[0-9]+)?)", s)
    if not m:
        return None
    try:
        v = float(m.group(2))
        if m.group(1) in ("<", "<="):
            return max(v * 0.5, 1e-12)
        return v
    except Exception:
        return None


def classify_modality(intv_str: str) -> str:
    """
    Strictly refined oncology therapeutic modality taxonomy.
    Explicitly separates ADCs (e.g., trastuzumab deruxtecan / trastuzumab emtansine / T-DM1 / T-DXd)
    from unconjugated naked trastuzumab so naked HER2 mAbs are NEVER misclassified as ADCs!
    """
    s = str(intv_str or "")
    # 1. Antibody-Drug Conjugates (strict payload/conjugate matching — no bare 'trastuzumab'!)
    adc_re = re.compile(
        r"deruxtecan|govitecan|vedotin|emtansine|ozogamicin|mafodotin|ravtansine|soravtansine|"
        r"tesirine|duocarmazine|ozogamicin|t-dm1|tdm1|t-dxd|tdxd|ado-trastuzumab|fam-trastuzumab|"
        r"sacituzumab|enfortumab|polatuzumab|brentuximab|loncastuximab|mirvetuximab|tisotumab|"
        r"belantamab|datopotamab|patritumab|inotuzumab|gemtuzumab|disitamab|telisotuzumab|"
        r"trastuzumab\s+emtansine|trastuzumab\s+deruxtecan",
        re.I,
    )
    # 2. Bispecifics & CAR-T / Cell-Redirecting Therapies
    bsab_cart_re = re.compile(
        r"teclistamab|elranatamab|talquetamab|linvoseltamab|epcoritamab|glofitamab|mosunetuzumab|"
        r"blinatumomab|tarlatamab|tebentafusp|amivantamab|cadonilimab|ivonescimab|zanidatamab|"
        r"axicabtagene|tisagenlecleucel|lisocabtagene|brexucabtagene|idecabtagene|ciltacabtagene|"
        r"car-t|car t|bispecific",
        re.I,
    )
    # 3. Immune Checkpoint Inhibitors (PD-1 / PD-L1 / CTLA-4 / LAG-3 / TIGIT)
    ici_re = re.compile(
        r"pembrolizumab|nivolumab|atezolizumab|durvalumab|ipilimumab|avelumab|cemiplimab|"
        r"tremelimumab|camrelizumab|sintilimab|tislelizumab|toripalimab|dostarlimab|relatlimab|"
        r"sugemalimab|serplulimab|penpulimab|zimberelimab|spartalizumab|retifanlimab|cosibelimab|"
        r"tiragolumab|vibostolimab|domvanalimab",
        re.I,
    )
    # 4. Small-Molecule Targeted / TKI / PARPi / CDK4/6i / BTKi / BCL2i / KRASi / PI3Ki / BRAFi / MEKi / mTORi / IDHi / FLT3i
    tki_re = re.compile(
        r"osimertinib|alectinib|lorlatinib|brigatinib|crizotinib|ceritinib|erlotinib|gefitinib|"
        r"afatinib|dacomitinib|lazertinib|sotorasib|adagrasib|lenvatinib|cabozantinib|axitinib|"
        r"sunitinib|sorafenib|pazopanib|regorafenib|tivozanib|fruquintinib|apatinib|anlotinib|"
        r"olaparib|niraparib|rucaparib|talazoparib|pamiparib|palbociclib|ribociclib|abemaciclib|"
        r"alpelisib|inavolisib|capivasertib|ipatasertib|ibrutinib|acalabrutinib|zanubrutinib|"
        r"pirtobrutinib|venetoclax|dabrafenib|trametinib|encorafenib|binimetinib|vemurafenib|"
        r"cobimetinib|selpercatinib|pralsetinib|capmatinib|tepotinib|savolitinib|tucatinib|"
        r"neratinib|lapatinib|pyrotinib|ruxolitinib|fedratinib|momelotinib|pacritinib|midostaurin|"
        r"gilteritinib|quizartinib|ivosidenib|enasidenib|vorasidenib|everolimus|temsirolimus|"
        r"belzutifan|erdafitinib|pemigatinib|futibatinib|asciminib|bosutinib|dasatinib|nilotinib|"
        r"ponatinib|imatinib|larotrectinib|entrectinib|repotrectinib|elacestrant|camizestrant|"
        r"sunitinib|vandetanib|nintedanib|cediranib|selumetinib|idelalisib|duvelisib|copanlisib|"
        r"umbralisib|acalabrutinib|zanubrutinib|bortezomib|carfilzomib|ixazomib|selinexor",
        re.I,
    )
    if adc_re.search(s):
        return "ADC"
    if bsab_cart_re.search(s):
        return "Bispecific/CAR-T"
    if ici_re.search(s):
        return "ICI"
    if tki_re.search(s):
        return "Targeted/TKI"
    return "Cytotoxic/Endocrine/Other"


def classify_tumor_lineage(conds_list) -> str:
    s = " ".join(str(c) for c in (conds_list or [])).lower()
    if re.search(r"lung|nsclc|sclc|mesothelioma|thoracic|bronch", s):
        return "Thoracic/Lung"
    if re.search(r"breast|mammary", s):
        return "Breast"
    # Short tokens are word-bounded. An unanchored "all" previously matched
    # "locally", "surgically", and "fallopian", sending gastric, renal, and
    # ovarian trials into the hematologic stratum.
    if re.search(
        r"leukem|leukaem|lymphom|myeloma|myelodysplas|myelofibros|hematolog|haematolog|"
        r"hodgkin|waldenstrom|polycythemia|lymphoblastic|"
        r"\b(cll|aml|cml|dlbcl)\b|\b(b-all|t-all)\b",
        s,
    ):
        return "Hematologic"
    if re.search(r"colorectal|colon|rectal|gastric|stomach|esophag|oesophag|pancrea|hepatocell|liver|biliary|cholangiocarc|gastrointestinal|gist|small bowel|anal", s):
        return "Gastrointestinal"
    if re.search(r"prostate|renal|kidney|urothel|bladder|testicular|penile|genitourinary", s):
        return "Genitourinary"
    if re.search(r"ovarian|ovary|endometr|cervic|uterine|vulvar|fallopian|peritoneal|gynecolog", s):
        return "Gynecologic"
    if re.search(r"melanoma|cutaneous|basal cell|merkel|skin", s):
        return "Melanoma/Skin"
    if re.search(r"head and neck|squamous cell carcinoma of head|nasopharyn|oropharyn|laryn|thyroid|glioblastoma|glioma|brain|cns|meningioma|sarcoma|neuroendocrine", s):
        return "Head&Neck/CNS/Sarcoma"
    return "Other/Pan-Solid"


def classify_setting(title_str: str, cond_str: str) -> str:
    s = f"{title_str} {cond_str}".lower()
    if re.search(r"\b(adjuvant|neoadjuvant|perioperative|resectable|early[- ]stage|stage i\b|stage ii\b|curative|localized|localised|postoperative)\b", s):
        return "Early/Curative"
    return "Advanced/Metastatic"


def match_flow_groups_to_exp_ctrl(arm_groups, flow_groups):
    """
    Deterministically map participantFlowModule groupIds (FG###) to EXPERIMENTAL vs CONTROL.
    Returns (exp_ids, ctrl_ids, mapping_method) or ([], [], 'unmapped').
    """
    if not flow_groups or len(flow_groups) < 2:
        return [], [], "lt2_flow_groups"

    exp_arms = [a for a in arm_groups if a.get("type") == "EXPERIMENTAL"]
    ctrl_arms = [a for a in arm_groups if a.get("type") in ("ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "NO_INTERVENTION", "SHAM_COMPARATOR")]

    if exp_arms and ctrl_arms:
        exp_ids, ctrl_ids = [], []
        for fg in flow_groups:
            fg_id = fg.get("id")
            fg_txt = f"{fg.get('title', '')} {fg.get('description', '')}"
            fg_toks = token_set(fg_txt)
            fg_norm = norm_text(fg.get("title", ""))

            # Compute best similarity against exp_arms vs ctrl_arms
            def best_sim(arms):
                best = 0.0
                for a in arms:
                    al = norm_text(a.get("label", ""))
                    if al and fg_norm and (al == fg_norm or al in fg_norm or fg_norm in al):
                        best = max(best, 1.0)
                    atoks = token_set(f"{a.get('label', '')} {' '.join(a.get('interventionNames', []))} {a.get('description', '')}")
                    if fg_toks and atoks:
                        jacc = len(fg_toks & atoks) / max(len(fg_toks | atoks), 1)
                        overlap = len(fg_toks & atoks) / max(min(len(fg_toks), len(atoks)), 1)
                        best = max(best, 0.5 * jacc + 0.5 * overlap)
                return best

            se = best_sim(exp_arms)
            sc = best_sim(ctrl_arms)
            # Tie-breaker: explicit placebo / control / standard / observation keywords
            low = fg.get("title", "").lower()
            if abs(se - sc) < 0.08:
                if re.search(r"\b(placebo|control|standard|observation|investigator.?s choice|best supportive|bsc|so[c]|usual care|chemotherapy alone)\b", low):
                    sc += 0.25
                elif re.search(r"\b(experimental|investigational)\b", low):
                    se += 0.25
            if se > sc:
                exp_ids.append(fg_id)
            elif sc > se:
                ctrl_ids.append(fg_id)

        if exp_ids and ctrl_ids:
            return exp_ids, ctrl_ids, "arm_type_matched"

        # Fallback for exact 2-arm parallel trials where armGroups[0]=EXP and armGroups[1]=CTRL
        if len(flow_groups) == 2 and len(arm_groups) == 2:
            t0, t1 = arm_groups[0].get("type"), arm_groups[1].get("type")
            if t0 == "EXPERIMENTAL" and t1 in ("ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "NO_INTERVENTION", "SHAM_COMPARATOR"):
                return [flow_groups[0]["id"]], [flow_groups[1]["id"]], "two_arm_order"
            if t1 == "EXPERIMENTAL" and t0 in ("ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "NO_INTERVENTION", "SHAM_COMPARATOR"):
                return [flow_groups[1]["id"]], [flow_groups[0]["id"]], "two_arm_order_rev"

    # Secondary fallback when arm types are all ACTIVE_COMPARATOR: detect Placebo / Control / Observation in flow title
    if len(flow_groups) == 2:
        t0 = str(flow_groups[0].get("title", "")).lower()
        t1 = str(flow_groups[1].get("title", "")).lower()
        ctrl_kw = re.compile(r"\b(placebo|observation|surveillance|best supportive|standard of care|soc|control|investigator.?s choice|physician.?s choice)\b", re.I)
        c0, c1 = bool(ctrl_kw.search(t0)), bool(ctrl_kw.search(t1))
        if c1 and not c0:
            return [flow_groups[0]["id"]], [flow_groups[1]["id"]], "keyword_ctrl"
        if c0 and not c1:
            return [flow_groups[1]["id"]], [flow_groups[0]["id"]], "keyword_ctrl_rev"

    return [], [], "unmapped"


def categorize_drop_reason(reason_type: str) -> str:
    t = str(reason_type or "").lower().strip()
    if re.search(r"adverse|toxic|safety|side effect|intolerab|teae|sae|\bae\b", t):
        return "ae"
    if re.search(r"withdraw.*subject|withdrew consent|patient.*withdraw|subject.*withdraw|participant.*withdraw|patient decision|subject decision|refus|declin|consent|voluntary", t):
        return "withdrawal"
    if re.search(r"lost to follow|ltfu", t):
        return "ltfu"
    if re.search(r"physician decision|investigator decision|clinical decision|protocol violation|protocol deviation|non[- ]?compliance", t):
        return "physician_protocol"
    if re.search(r"death|died|fatal|deceased", t):
        return "death"
    if re.search(r"progress|relapse|recurrence|lack of efficacy|disease|worsen|ineff|treatment failure", t):
        return "progression"
    if re.search(r"sponsor|terminated|closed|administrative|completed|end of study", t):
        return "admin"
    return "other"


_SUBSET_RE = re.compile(
    r"subgroup|exploratory|per[- ]protocol|biomarker[- ]evaluable|sensitivity analysis|"
    r"pd[- ]?l1\s*(high|positive|≥|>=|\d)|cps\s*[≥>=]\s*\d",
    re.I,
)


def population_class(title: str, gdesc: str) -> str:
    """Overall versus within-trial subset. Biomarker-defined trial populations are not subsets."""
    if _SUBSET_RE.search(f"{title} {gdesc}"):
        return "subset"
    return "overall"


def select_matched_hr_pair(pfs_cands, os_cands):
    """
    Prefer a PFS/OS pair drawn from the same population class.
    Independent top-priority selection can pair a subset PFS contrast with an overall OS contrast.
    """
    if not pfs_cands and not os_cands:
        return None, None, "none"
    if not pfs_cands:
        return None, os_cands[0], "os_only"
    if not os_cands:
        return pfs_cands[0], None, "pfs_only"

    def best_pair(pop):
        pairs = [
            (p, o)
            for p in pfs_cands if p["population"] == pop
            for o in os_cands if o["population"] == pop
        ]
        if not pairs:
            return None
        return max(pairs, key=lambda t: t[0]["prio"] + t[1]["prio"])

    hit = best_pair("overall") or best_pair("subset")
    if hit:
        p, o = hit
        changed = (p is not pfs_cands[0]) or (o is not os_cands[0])
        status = "matched_overall" if p["population"] == "overall" else "matched_subset"
        if changed:
            status += "_reselected"
        return p, o, status
    return pfs_cands[0], os_cands[0], "mismatched"


def extract_hr_for_endpoint(outcome_measures, arm_groups, endpoint_kind="pfs", return_all=False):
    """
    Deterministically extract structured Hazard Ratio (HR), 95% CI, SE(log HR), p-value,
    and arm median survival from CT.gov resultsSection.outcomeMeasuresModule.
    Verifies arm direction (Exp vs Ctrl) using group titles + arm medians + comments!
    """
    pfs_re = re.compile(
        r"\b(progression[- ]free survival|pfs|event[- ]free survival|efs|disease[- ]free survival|dfs|"
        r"recurrence[- ]free survival|rfs|relapse[- ]free survival|invasive disease[- ]free survival|idfs|"
        r"metastasis[- ]free survival|mfs|radiographic progression[- ]free survival|rpfs)\b",
        re.I,
    )
    os_re = re.compile(r"\b(overall survival|os)\b", re.I)
    exclude_pfs = re.compile(r"\bpfs2\b|progression[- ]free survival\s*2|rate at|percentage|proportion|without|time to next|subsequent|second progression|update|extended collection", re.I)
    exclude_os = re.compile(r"rate at|percentage|proportion|progression|event[- ]free|disease[- ]free|relapse[- ]free|recurrence[- ]free|without|update|extended collection", re.I)
    hr_param_re = re.compile(r"hazard|cox", re.I)

    candidates = []
    for idx, om in enumerate(outcome_measures or []):
        om_type = str(om.get("type", "")).upper()
        if om_type == "POST_HOC":
            continue
        title = str(om.get("title", ""))
        if endpoint_kind == "pfs":
            if not pfs_re.search(title) or exclude_pfs.search(title):
                continue
        else:
            if not os_re.search(title) or exclude_os.search(title):
                continue

        # Build outcome group lookup & medians
        og_list = om.get("groups", [])
        og_by_id = {g["id"]: g for g in og_list if "id" in g}
        exp_og, ctrl_og, _ = match_flow_groups_to_exp_ctrl(arm_groups, og_list)
        # Extract median values per OG
        medians = {}
        for cls in om.get("classes", [])[:1]:
            for cat in cls.get("categories", [])[:1]:
                for meas in cat.get("measurements", []):
                    v = parse_float(meas.get("value"))
                    if v is not None and v > 0:
                        medians[meas.get("groupId")] = v

        med_exp = float(np.mean([medians[g] for g in exp_og if g in medians])) if any(g in medians for g in exp_og) else None
        med_ctrl = float(np.mean([medians[g] for g in ctrl_og if g in medians])) if any(g in medians for g in ctrl_og) else None
        unit = str(om.get("unitOfMeasure", "")).lower()
        # Normalize median to months if in days/weeks/years
        for k in ("day", "week", "year"):
            if k in unit:
                factor = {"day": 1 / 30.4375, "week": 7 / 30.4375, "year": 12.0}[k]
                if med_exp is not None:
                    med_exp *= factor
                if med_ctrl is not None:
                    med_ctrl *= factor
                break

        for a_idx, a in enumerate(om.get("analyses", [])):
            pt = str(a.get("paramType", ""))
            smeth = str(a.get("statisticalMethod", ""))
            if not (hr_param_re.search(pt) or ("hazard" in smeth.lower())):
                continue
            hr = parse_float(a.get("paramValue"))
            if hr is None or not (0.05 <= hr <= 8.0):
                continue
            lo = parse_float(a.get("ciLowerLimit"))
            hi = parse_float(a.get("ciUpperLimit"))
            ci_pct = parse_float(a.get("ciPctValue")) or 95.0
            ci_sides = str(a.get("ciNumSides", "TWO_SIDED")).upper()
            pval = parse_pvalue(a.get("pValue"))

            # Valid CI check
            has_valid_ci = (lo is not None and hi is not None and 0.01 < lo < hr < hi < 30.0)
            if has_valid_ci:
                if ci_sides == "ONE_SIDED":
                    z = stats.norm.ppf(ci_pct / 100.0)
                else:
                    z = stats.norm.ppf(0.5 + ci_pct / 200.0)
                if z <= 0.5:
                    z = 1.95996398454
                se = (math.log(hi) - math.log(lo)) / (2.0 * z)
                # Standardize CI to 95% two-sided
                lo95 = math.exp(math.log(hr) - 1.95996398454 * se)
                hi95 = math.exp(math.log(hr) + 1.95996398454 * se)
            elif pval is not None and 0 < pval < 0.999 and abs(math.log(hr)) > 1e-4:
                z_p = abs(stats.norm.ppf(pval / 2.0))
                se = abs(math.log(hr)) / max(z_p, 1e-3)
                if not (0.02 <= se <= 1.5):
                    continue
                lo95 = math.exp(math.log(hr) - 1.95996398454 * se)
                hi95 = math.exp(math.log(hr) + 1.95996398454 * se)
            else:
                continue

            if not (0.02 <= se <= 1.2):
                continue

            # Check arm comparison orientation ONLY when explicit text confirms Control/Placebo vs Experimental
            # (ClinicalTrials.gov sponsors canonically report Cox HR as Experimental vs Control;
            #  never flip heuristically on arm medians which can reflect rate/subgroup rows.)
            inverted = False
            gdesc = f"{a.get('groupDescription', '')} {a.get('statisticalComment', '')} {a.get('estimateComment', '')}".lower()
            if re.search(r"(placebo|control arm|comparator arm|standard[- ]of[- ]care)\s*(vs\.?|versus|/|:|over)\s*(experimental|investigational|active)", gdesc):
                inverted = True

            if inverted:
                hr = 1.0 / hr
                lo95, hi95 = 1.0 / hi95, 1.0 / lo95

            if pval is None:
                z_calc = abs(math.log(hr)) / se
                pval = float(2.0 * (1.0 - stats.norm.cdf(z_calc)))

            # Priority score: PRIMARY > SECONDARY, BICR/ITT preferred, valid explicit CI preferred, earlier analysis preferred
            prio = 0
            if om_type == "PRIMARY":
                prio += 100
            elif om_type == "SECONDARY":
                prio += 50
            if has_valid_ci:
                prio += 20
            if "itt" in title.lower() or "intent" in gdesc or "all randomized" in gdesc or "overall population" in gdesc:
                prio += 15
            if "bicr" in title.lower() or "independent" in title.lower():
                prio += 5
            if re.search(r"subgroup|pd-l1|biomarker|exploratory|sensitivity|per[- ]protocol", title.lower() + " " + gdesc):
                prio -= 25
            prio -= (idx * 0.5 + a_idx * 0.2)

            candidates.append({
                "prio": prio,
                "om_type": om_type,
                "title": title[:160],
                "hr": hr,
                "lo95": lo95,
                "hi95": hi95,
                "se_loghr": se,
                "pval": pval,
                "med_exp": med_exp,
                "med_ctrl": med_ctrl,
                "inverted_corrected": inverted,
                "n_groups": len(og_list),
                "population": population_class(title, gdesc),
            })

    if not candidates:
        return [] if return_all else None
    candidates.sort(key=lambda x: x["prio"], reverse=True)
    if return_all:
        return candidates
    return candidates[0]


def dersimonian_laird(y, se):
    """DerSimonian-Laird random-effects meta-analysis on log-scale effects y with standard errors se."""
    y = np.asarray(y, dtype=float)
    se = np.asarray(se, dtype=float)
    mask = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[mask], se[mask]
    k = len(y)
    if k == 0:
        return None
    if k == 1:
        est = float(y[0])
        s = float(se[0])
        return {
            "k": 1, "est_log": est, "se_log": s,
            "est": math.exp(est), "ci_lo": math.exp(est - 1.959964 * s), "ci_hi": math.exp(est + 1.959964 * s),
            "p": float(2 * (1 - stats.norm.cdf(abs(est) / s))), "I2": 0.0, "Q": 0.0, "tau2": 0.0
        }
    w = 1.0 / (se ** 2)
    y_fe = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - y_fe) ** 2))
    df = k - 1
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (se ** 2 + tau2)
    y_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(y_re) / se_re))) if se_re > 0 else 1.0
    return {
        "k": int(k),
        "est_log": y_re,
        "se_log": se_re,
        "est": math.exp(y_re),
        "ci_lo": math.exp(y_re - 1.959964 * se_re),
        "ci_hi": math.exp(y_re + 1.959964 * se_re),
        "p": p,
        "I2": round(I2, 1),
        "Q": round(Q, 2),
        "tau2": round(tau2, 5),
    }


def weighted_surrogate_regression(log_pfs, log_os, weights, n_boot=1000):
    """
    Weighted trial-level linear regression: log(HR_OS) = alpha + beta * log(HR_PFS).
    Computes weighted R^2 (with bootstrap 95% CI), slope, intercept, and Surrogate Threshold Effect (STE)
    per Burzykowski & Buyse (2006) (exact maximum HR_PFS whose 95% prediction interval upper bound < 1.0).
    """
    x = np.asarray(log_pfs, dtype=float)
    y = np.asarray(log_os, dtype=float)
    w = np.asarray(weights, dtype=float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[m], y[m], w[m]
    n = len(x)
    if n < 5:
        return None
    X = sm.add_constant(x)
    fit = sm.WLS(y, X, weights=w).fit()
    alpha, beta = float(fit.params[0]), float(fit.params[1])
    se_a, se_b = float(fit.bse[0]), float(fit.bse[1])
    p_b = float(fit.pvalues[1])
    # Weighted R^2
    y_bar = np.sum(w * y) / np.sum(w)
    ss_tot = np.sum(w * (y - y_bar) ** 2)
    y_hat = alpha + beta * x
    ss_res = np.sum(w * (y - y_hat) ** 2)
    r2 = max(0.0, float(1.0 - ss_res / ss_tot)) if ss_tot > 0 else 0.0
    # Weighted Pearson r
    x_bar = np.sum(w * x) / np.sum(w)
    cov_xy = np.sum(w * (x - x_bar) * (y - y_bar))
    var_x = np.sum(w * (x - x_bar) ** 2)
    var_y = np.sum(w * (y - y_bar) ** 2)
    r_w = float(cov_xy / math.sqrt(max(var_x * var_y, 1e-12)))

    # Residual variance for prediction interval (Burzykowski & Buyse 2006 STE)
    # Using weighted mean residual variance (unweighted residual scale normalized by mean weight)
    w_norm = w / np.mean(w)
    sigma2_res = float(np.sum(w_norm * (y - y_hat) ** 2) / max(n - 2, 1))
    cov_params = fit.cov_params()
    t_crit = float(stats.t.ppf(0.975, df=max(n - 2, 1)))

    # Search grid for x0 = log(HR_PFS) in [-2.5, 0.0] where upper 95% PI(x0) <= 0 (i.e. HR_OS <= 1.0)
    grid = np.linspace(-2.5, 0.0, 2501)
    ste_hr = None
    for x0 in reversed(grid):
        v = np.array([1.0, x0])
        pred = alpha + beta * x0
        pred_var = float(v @ cov_params @ v) + sigma2_res
        upper = pred + t_crit * math.sqrt(max(pred_var, 0.0))
        if upper < 0.0:
            ste_hr = math.exp(float(x0))
            break

    # Bootstrap 95% CI for weighted R^2 and slope
    boot_r2 = []
    boot_b = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        xb, yb, wb = x[idx], y[idx], w[idx]
        if np.std(xb) < 1e-6:
            continue
        yb_bar = np.sum(wb * yb) / np.sum(wb)
        xb_bar = np.sum(wb * xb) / np.sum(wb)
        vx = np.sum(wb * (xb - xb_bar) ** 2)
        vy = np.sum(wb * (yb - yb_bar) ** 2)
        if vx <= 1e-10 or vy <= 1e-10:
            continue
        bb = np.sum(wb * (xb - xb_bar) * (yb - yb_bar)) / vx
        r2b = (np.sum(wb * (xb - xb_bar) * (yb - yb_bar)) ** 2) / (vx * vy)
        boot_r2.append(float(r2b))
        boot_b.append(float(bb))

    return {
        "n": int(n),
        "alpha": round(alpha, 4),
        "alpha_se": round(se_a, 4),
        "beta": round(beta, 4),
        "beta_ci_lo": round(float(beta - 1.959964 * se_b), 4),
        "beta_ci_hi": round(float(beta + 1.959964 * se_b), 4),
        "beta_p": p_b,
        "weighted_r": round(r_w, 4),
        "weighted_r2": round(r2, 4),
        "weighted_r2_ci_lo": round(float(np.percentile(boot_r2, 2.5)), 4) if boot_r2 else None,
        "weighted_r2_ci_hi": round(float(np.percentile(boot_r2, 97.5)), 4) if boot_r2 else None,
        "ste_hr_pfs": round(ste_hr, 3) if ste_hr is not None else None,
    }


def bivariate_re_surrogacy(log_pfs, log_os, se_pfs, se_os, rho_w=0.5, n_boot=200):
    """
    Maximum-likelihood bivariate random-effects measurement-error model for (log HR_PFS, log HR_OS)
    incorporating sampling variances (se_pfs^2, se_os^2) and within-trial covariance rho_w * se_pfs * se_os
    (Van Houwelingen et al., 2002; Buyse et al., 2000). De-attenuates trial-level R^2_trial and slope.
    """
    y1 = np.asarray(log_pfs, dtype=float)
    y2 = np.asarray(log_os, dtype=float)
    s1 = np.asarray(se_pfs, dtype=float)
    s2 = np.asarray(se_os, dtype=float)
    m = np.isfinite(y1) & np.isfinite(y2) & np.isfinite(s1) & np.isfinite(s2) & (s1 > 0) & (s2 > 0)
    y1, y2, s1, s2 = y1[m], y2[m], s1[m], s2[m]
    n = len(y1)
    if n < 15:
        return None

    def _fit(a1, a2, e1, e2):
        def nll(th):
            m1, m2, lt1, lt2, ar = th
            t1 = math.exp(np.clip(lt1, -6.0, 2.0))
            t2 = math.exp(np.clip(lt2, -6.0, 2.0))
            rb = math.tanh(np.clip(ar, -4.0, 4.0))
            v11 = t1 * t1 + e1 * e1
            v22 = t2 * t2 + e2 * e2
            v12 = rb * t1 * t2 + rho_w * e1 * e2
            det = v11 * v22 - v12 * v12
            if np.any(det <= 1e-12):
                return 1e12
            d1 = a1 - m1
            d2 = a2 - m2
            q = (v22 * d1 * d1 - 2.0 * v12 * d1 * d2 + v11 * d2 * d2) / det
            return 0.5 * float(np.sum(np.log(det) + q))

        init = [float(np.mean(a1)), float(np.mean(a2)), math.log(0.25), math.log(0.15), 0.7]
        res = minimize(nll, init, method="BFGS")
        t1 = math.exp(np.clip(res.x[2], -6.0, 2.0))
        t2 = math.exp(np.clip(res.x[3], -6.0, 2.0))
        rb = math.tanh(np.clip(res.x[4], -4.0, 4.0))
        return t1, t2, rb, rb * rb, rb * (t2 / max(t1, 1e-6))

    t1, t2, rb, r2_me, slope_me = _fit(y1, y2, s1, s2)
    b_rng = np.random.default_rng(SEED + int(round(rho_w * 100)) + n)
    br2, bsl = [], []
    for _ in range(n_boot):
        idx = b_rng.integers(0, n, size=n)
        try:
            _, _, _, r2_b, sl_b = _fit(y1[idx], y2[idx], s1[idx], s2[idx])
            if np.isfinite(r2_b) and np.isfinite(sl_b):
                br2.append(r2_b)
                bsl.append(sl_b)
        except Exception:
            continue
    return {
        "n": int(n),
        "rho_within": float(rho_w),
        "tau_pfs": round(t1, 4),
        "tau_os": round(t2, 4),
        "rho_trial": round(rb, 4),
        "r2_trial_me": round(r2_me, 4),
        "r2_trial_me_ci_lo": round(float(np.percentile(br2, 2.5)), 4) if br2 else None,
        "r2_trial_me_ci_hi": round(float(np.percentile(br2, 97.5)), 4) if br2 else None,
        "structural_slope": round(slope_me, 4),
        "structural_slope_ci_lo": round(float(np.percentile(bsl, 2.5)), 4) if bsl else None,
        "structural_slope_ci_hi": round(float(np.percentile(bsl, 97.5)), 4) if bsl else None,
    }


def compute_rmst(times, events, tau):
    """Exact Kaplan-Meier Restricted Mean Survival Time (RMST) and Greenwood variance up to tau."""
    kmf = KaplanMeierFitter()
    kmf.fit(times, events)
    sf = kmf.survival_function_["KM_estimate"]
    t_vals = sf.index.to_numpy(dtype=float)
    s_vals = sf.to_numpy(dtype=float)

    # Filter <= tau and append tau
    mask = t_vals <= tau
    t_sub = np.append(t_vals[mask], tau)
    s_sub = s_vals[mask]
    dt = np.diff(t_sub)
    rmst = float(np.sum(s_sub * dt))

    # Greenwood variance of RMST: sum_{t_j <= tau} (A_j)^2 * d_j / (n_j * (n_j - d_j))
    et = kmf.event_table
    ev_times = et.index.to_numpy(dtype=float)
    d_j = et["observed"].to_numpy(dtype=float)
    n_j = et["at_risk"].to_numpy(dtype=float)
    var = 0.0
    for j in range(len(ev_times)):
        if ev_times[j] <= tau and d_j[j] > 0 and n_j[j] > d_j[j]:
            # Area under S(t) from ev_times[j] to tau
            m_after = t_vals >= ev_times[j]
            m_after &= t_vals <= tau
            t_a = np.append(t_vals[m_after], tau)
            s_a = s_vals[m_after]
            A_j = float(np.sum(s_a * np.diff(t_a)))
            var += (A_j ** 2) * d_j[j] / (n_j[j] * (n_j[j] - d_j[j]))
    return rmst, math.sqrt(max(var, 0.0))


def fit_cox_two_arm(df_arm, t_col="time", e_col="event", g_col="arm_exp"):
    """Exact Cox PH HR (Exp vs Ctrl), 95% CI, log-rank p, Reverse-KM censoring HR, and RMST diff."""
    d = df_arm[[t_col, e_col, g_col]].dropna().copy()
    d[t_col] = d[t_col].astype(float)
    d[e_col] = d[e_col].astype(int)
    d[g_col] = d[g_col].astype(int)
    d = d[d[t_col] >= 0]
    d.loc[d[t_col] == 0, t_col] = 0.01

    cph = CoxPHFitter()
    cph.fit(d, duration_col=t_col, event_col=e_col)
    beta = float(cph.params_[g_col])
    se = float(cph.standard_errors_[g_col])
    hr = math.exp(beta)
    ci_lo = math.exp(beta - 1.959964 * se)
    ci_hi = math.exp(beta + 1.959964 * se)
    p_cox = float(cph.summary.loc[g_col, "p"])

    g1 = d[d[g_col] == 1]
    g0 = d[d[g_col] == 0]
    lr = logrank_test(g1[t_col], g0[t_col], g1[e_col], g0[e_col])

    # Median survival
    km1, km0 = KaplanMeierFitter(), KaplanMeierFitter()
    km1.fit(g1[t_col], g1[e_col])
    km0.fit(g0[t_col], g0[e_col])
    med1 = float(km1.median_survival_time_) if np.isfinite(km1.median_survival_time_) else None
    med0 = float(km0.median_survival_time_) if np.isfinite(km0.median_survival_time_) else None

    # Reverse-KM Censoring HR (Schemper & Smith 1996: event = 1 - observed_event)
    d_rev = d.copy()
    d_rev["rev_event"] = 1 - d_rev[e_col]
    hr_censor = 1.0
    p_censor = 1.0
    try:
        cph_rev = CoxPHFitter()
        cph_rev.fit(d_rev[[t_col, "rev_event", g_col]], duration_col=t_col, event_col="rev_event")
        hr_censor = math.exp(float(cph_rev.params_[g_col]))
        p_censor = float(cph_rev.summary.loc[g_col, "p"])
    except Exception:
        pass

    # Early non-administrative censoring (< 75th percentile of max follow-up)
    admin_cut = 0.75 * float(min(g1[t_col].max(), g0[t_col].max()))
    c_early_1 = float(((g1[e_col] == 0) & (g1[t_col] < admin_cut)).mean() * 100.0)
    c_early_0 = float(((g0[e_col] == 0) & (g0[t_col] < admin_cut)).mean() * 100.0)
    delta_c_early = c_early_1 - c_early_0

    # RMST difference at tau = min(max_t_exp, max_t_ctrl)
    tau = float(min(g1[t_col].max(), g0[t_col].max()))
    r1, se1 = compute_rmst(g1[t_col], g1[e_col], tau)
    r0, se0 = compute_rmst(g0[t_col], g0[e_col], tau)
    drmst = r1 - r0
    drmst_se = math.sqrt(se1 ** 2 + se0 ** 2)

    return {
        "n_exp": int(len(g1)),
        "n_ctrl": int(len(g0)),
        "events_exp": int(g1[e_col].sum()),
        "events_ctrl": int(g0[e_col].sum()),
        "hr": hr,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "se_loghr": se,
        "p_cox": p_cox,
        "p_logrank": float(lr.p_value),
        "med_exp": med1,
        "med_ctrl": med0,
        "rev_km_hr_censor": hr_censor,
        "rev_km_p": p_censor,
        "early_cens_exp_pct": c_early_1,
        "early_cens_ctrl_pct": c_early_0,
        "delta_c_early_pp": delta_c_early,
        "admin_cutoff_time": admin_cut,
        "tau_rmst": tau,
        "drmst": drmst,
        "drmst_se": drmst_se,
        "drmst_ci_lo": drmst - 1.959964 * drmst_se,
        "drmst_ci_hi": drmst + 1.959964 * drmst_se,
    }


def guyot_reconstruct_arm(t_grid, s_grid, t_risk, n_risk, tot_events=None):
    """
    Exact Guyot et al. (2012, BMC Med Res Methodol) / IPDfromKM (Liu et al. 2021) iterative
    algorithm with exact integer cumulative event/censoring allocation across at-risk intervals.
    """
    t_grid = np.asarray(t_grid, dtype=float)
    s_grid = np.clip(np.asarray(s_grid, dtype=float), 0.0, 1.0)
    s_grid = np.minimum.accumulate(s_grid)
    t_risk = np.asarray(t_risk, dtype=float)
    n_risk = np.asarray(n_risk, dtype=float)

    n_int = len(t_risk) - 1
    # Exact contiguous partition of t_grid indices aligned to risk-table timepoints
    risk_idx = [int(np.argmin(np.abs(t_grid - tr))) for tr in t_risk]
    risk_idx[0] = 0
    for i in range(1, len(risk_idx)):
        if risk_idx[i] <= risk_idx[i - 1]:
            risk_idx[i] = min(risk_idx[i - 1] + 1, len(t_grid) - 1)

    n_k = len(t_grid)
    d_int = np.zeros(n_k, dtype=int)
    c_int = np.zeros(n_k, dtype=int)
    curr_s_carry = float(s_grid[0])
    curr_n_carry = float(n_risk[0])

    for i in range(n_int):
        l, u = risk_idx[i], risk_idx[i + 1]
        if u <= l:
            continue
        n_start = float(n_risk[i])
        n_end_target = float(n_risk[i + 1])
        s_start = curr_s_carry if curr_s_carry > 1e-8 else max(float(s_grid[l]), 1e-6)
        s_end = float(s_grid[u])
        # Initial Guyot estimate of censored subjects in interval [l, u)
        nc_i = int(round(max(0.0, n_start * (s_end / max(s_start, 1e-6)) - n_end_target)))
        nc_i = min(nc_i, int(round(n_start)))

        best_d = None
        best_c = None
        best_end_n = n_start
        best_end_s = s_start
        for _ in range(50):
            c_loc = np.zeros(u - l, dtype=int)
            if nc_i > 0:
                pos = np.linspace(0, max(u - l - 1, 0), nc_i)
                for p in pos:
                    c_loc[int(round(p))] += 1

            d_loc = np.zeros(u - l, dtype=int)
            curr_n = n_start
            curr_s = s_start
            for idx_rel, k in enumerate(range(l, u)):
                ck = int(c_loc[idx_rel])
                if curr_s > 1e-8 and curr_n > 0:
                    target_s = float(s_grid[k + 1])
                    dk_real = curr_n * (1.0 - target_s / curr_s)
                    dk = int(round(max(0.0, dk_real)))
                else:
                    dk = 0
                dk = min(dk, max(0, int(round(curr_n))))
                d_loc[idx_rel] = dk
                if curr_n > 0 and dk > 0:
                    curr_s = curr_s * (1.0 - dk / curr_n)
                ck = min(ck, max(0, int(round(curr_n)) - dk))
                c_loc[idx_rel] = ck
                curr_n = max(0.0, curr_n - dk - ck)

            best_d, best_c, best_end_n, best_end_s = d_loc, c_loc, curr_n, curr_s
            err = int(round(curr_n - n_end_target))
            if err == 0:
                break
            nc_new = int(np.clip(nc_i + err, 0, int(round(n_start))))
            if nc_new == nc_i:
                break
            nc_i = nc_new

        for idx_rel, k in enumerate(range(l, u)):
            d_int[k] = best_d[idx_rel]
            c_int[k] = best_c[idx_rel]
        curr_n_carry = best_end_n
        curr_s_carry = best_end_s

    # Tail beyond last risk-table timepoint
    last_u = risk_idx[-1]
    curr_n = curr_n_carry
    curr_s = curr_s_carry
    for k in range(last_u, n_k - 1):
        if curr_s > 1e-8 and curr_n > 0:
            dk = int(round(max(0.0, curr_n * (1.0 - float(s_grid[k + 1]) / curr_s))))
            dk = min(dk, int(round(curr_n)))
        else:
            dk = 0
        d_int[k] = dk
        if curr_n > 0 and dk > 0:
            curr_s = curr_s * (1.0 - dk / curr_n)
        curr_n = max(0.0, curr_n - dk)
    c_int[-1] += int(round(max(0.0, curr_n)))

    times_out, events_out = [], []
    for k in range(n_k):
        tk_ev = float(t_grid[min(k + 1, n_k - 1)])
        tk_ce = float(0.5 * (t_grid[k] + t_grid[min(k + 1, n_k - 1)]))
        if d_int[k] > 0:
            times_out.extend([tk_ev] * int(d_int[k]))
            events_out.extend([1] * int(d_int[k]))
        if c_int[k] > 0:
            times_out.extend([tk_ce] * int(c_int[k]))
            events_out.extend([0] * int(c_int[k]))

    tot_n = int(round(n_risk[0]))
    if len(times_out) < tot_n:
        diff = tot_n - len(times_out)
        times_out.extend([float(t_grid[-1])] * diff)
        events_out.extend([0] * diff)
    elif len(times_out) > tot_n:
        excess = len(times_out) - tot_n
        c_idxs = [i for i in range(len(events_out) - 1, -1, -1) if events_out[i] == 0]
        drop_set = set(c_idxs[:excess])
        times_out = [t for i, t in enumerate(times_out) if i not in drop_set]
        events_out = [e for i, e in enumerate(events_out) if i not in drop_set]

    return pd.DataFrame({"time": times_out, "event": events_out})


def reconstruct_two_arm_benchmark(df_true, n_grid=200, risk_step=None):
    """
    Simulate published KM digitization (200 discrete time points + standard publication at-risk table:
    3-month intervals for shorter PFS/follow-up <= 48 mo, 6-month intervals for long-term OS/RFS)
    from true IPD and reconstruct IPD deterministically via Guyot (2012) algorithm.
    """
    rec_frames = []
    for arm_val in (1, 0):
        sub = df_true[df_true["arm_exp"] == arm_val]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["time"], sub["event"])
        t_max = float(sub["time"].max())
        t_grid = np.linspace(0.0, t_max, n_grid)
        s_grid = np.array([float(kmf.predict(t)) for t in t_grid])
        # Publication-standard at-risk ticks: 3 mo for <=48 mo follow-up, 6 mo for >48 mo
        if risk_step is None:
            step = 3.0 if t_max <= 48.0 else 6.0
        else:
            step = risk_step
        t_risk = np.arange(0.0, t_max + 1e-9, step)
        if t_risk[-1] < t_max * 0.9:
            t_risk = np.append(t_risk, t_max)
        n_risk = np.array([int((sub["time"] >= tr).sum()) for tr in t_risk], dtype=float)
        rec = guyot_reconstruct_arm(t_grid, s_grid, t_risk, n_risk)
        rec["arm_exp"] = arm_val
        rec_frames.append(rec)
    return pd.concat(rec_frames, ignore_index=True)


def jackson_white_tipping_point_ipd(df_arm, lambdas=(1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0), M=100, cap_frac=1.0, target_arm=1):
    """
    Jackson & White (2014, Stat Med, PMID 25060703) Delta-Adjusted Informative-Censoring Multiple Imputation
    with Rubin's Rules Pooling!
    Strictly enforces the Tight Radiographic Censoring Bound:
      - ONLY early non-administrative censorings (t_censor < 0.75 * min(max_t_exp, max_t_ctrl)) in the
        specified target_arm (default Experimental arm = 1) are eligible for post-censoring hazard inflation lambda.
      - Administrative end-of-study censorings (>= 0.75 * max_followup) remain 100% UNTOUCHED.
      - cap_frac in {0.50, 0.75, 1.00} tests sensitivity gradients for the fraction of early non-administrative
        censorings whose imaging stopped prior to radiographic progression.
    Returns per-lambda Rubin-pooled HR, 95% CI, p-value, and exact tipping-point lambda* (where p >= 0.05).
    """
    keep_cols = ["time", "event", "arm_exp"]
    has_death = "death_time" in df_arm.columns and "death_event" in df_arm.columns
    if has_death:
        keep_cols += ["death_time", "death_event"]
    d = df_arm[keep_cols].dropna(subset=["time", "event", "arm_exp"]).copy()
    d["time"] = d["time"].astype(float)
    d["event"] = d["event"].astype(int)
    d["arm_exp"] = d["arm_exp"].astype(int)
    d.loc[d["time"] <= 0, "time"] = 0.01
    if has_death:
        d["death_time"] = pd.to_numeric(d["death_time"], errors="coerce")
        d["death_event"] = pd.to_numeric(d["death_event"], errors="coerce").fillna(0).astype(int)

    g1 = d[d["arm_exp"] == 1]
    g0 = d[d["arm_exp"] == 0]
    admin_cut = 0.75 * float(min(g1["time"].max(), g0["time"].max()))
    t_max_study = float(max(g1["time"].max(), g0["time"].max()))

    # Fit Weibull baseline survival in the target arm to draw conditional residual failure times
    # S(t) = exp(-(t / scale)^shape); conditional survival past c under hazard multiplier lambda:
    # S_cond(t | T > c, lambda) = exp(-lambda * ((t/scale)^shape - (c/scale)^shape))
    sub_t = d[d["arm_exp"] == target_arm]
    # MLE / moment Weibull fit on target arm via lifelines WeibullFitter
    from lifelines import WeibullFitter
    wf = WeibullFitter()
    wf.fit(sub_t["time"], sub_t["event"])
    w_scale = float(wf.lambda_)
    w_shape = float(wf.rho_)

    # Identify early non-administrative censored indices in target_arm.
    # For cause-specific recurrence with competing mortality, a patient who died without recurrence
    # (death_event == 1 and time >= death_time) already experienced the competing event and is excluded
    # from recurrence imputation. For alive-censored patients, we fit the empirical cause-specific
    # Weibull hazard of competing death-without-recurrence in target_arm so imputed recurrences
    # compete explicitly against mortality and are never placed after an observed or latent death.
    elig_mask = (d["arm_exp"] == target_arm) & (d["event"] == 0) & (d["time"] < admin_cut)
    w_cmp_scale = w_cmp_shape = None
    if has_death:
        competing_death = (d["death_event"] == 1) & d["death_time"].notna() & (d["time"] + 1e-8 >= d["death_time"])
        elig_mask = elig_mask & ~competing_death
        sub_cmp_ev = ((sub_t["event"] == 0) & (sub_t["death_event"] == 1) & sub_t["death_time"].notna() & (sub_t["time"] + 1e-8 >= sub_t["death_time"])).astype(int)
        if int(sub_cmp_ev.sum()) >= 5:
            wf_cmp = WeibullFitter()
            wf_cmp.fit(sub_t["time"], sub_cmp_ev)
            w_cmp_scale = float(wf_cmp.lambda_)
            w_cmp_shape = float(wf_cmp.rho_)
    elig_idx = d.index[elig_mask].to_numpy()
    n_elig_total = len(elig_idx)
    n_capped = max(0, int(round(n_elig_total * cap_frac)))

    results = []
    for lam in lambdas:
        if lam <= 1.0 + 1e-9 or n_capped == 0:
            base = fit_cox_two_arm(d)
            results.append({
                "lambda": float(lam),
                "hr": base["hr"],
                "ci_lo": base["ci_lo"],
                "ci_hi": base["ci_hi"],
                "p": base["p_cox"],
                "n_imputed_per_draw": 0,
            })
            continue

        betas = []
        vars_w = []
        for _ in range(M):
            d_imp = d.copy()
            # Choose n_capped early non-admin censorings (if cap_frac < 1, random subsample of early censorings)
            chosen = elig_idx if n_capped >= n_elig_total else RNG.choice(elig_idx, size=n_capped, replace=False)
            c_times = d_imp.loc[chosen, "time"].to_numpy(dtype=float)
            u = RNG.uniform(1e-6, 1.0 - 1e-6, size=len(c_times))
            # Inverse-CDF draw under post-censoring hazard multiplier lam
            # -log(u) = lam * ((T/scale)^shape - (c/scale)^shape)
            h_c = (c_times / w_scale) ** w_shape
            h_new = h_c - np.log(u) / lam
            t_new = w_scale * (h_new ** (1.0 / w_shape))
            # Administratively censor imputed times exceeding study end t_max_study
            ev_new = (t_new <= t_max_study).astype(int)
            t_new = np.minimum(t_new, t_max_study)
            if has_death:
                # 1. Latent competing death-without-recurrence draw (cause-specific MI)
                if w_cmp_scale is not None and w_cmp_shape is not None:
                    u_cmp = RNG.uniform(1e-6, 1.0 - 1e-6, size=len(c_times))
                    hc_cmp = (c_times / w_cmp_scale) ** w_cmp_shape
                    t_cmp = w_cmp_scale * ((hc_cmp - np.log(u_cmp)) ** (1.0 / w_cmp_shape))
                    died_first = t_cmp < t_new
                    t_new = np.where(died_first, np.minimum(t_cmp, t_max_study), t_new)
                    ev_new = np.where(died_first, 0, ev_new)
                # 2. Never impute recurrence past an actually observed death (death_event == 1 only!)
                dt = d_imp.loc[chosen, "death_time"].to_numpy(dtype=float)
                de = d_imp.loc[chosen, "death_event"].to_numpy(dtype=int)
                beyond = (de == 1) & np.isfinite(dt) & (t_new > dt)
                t_new = np.where(beyond, dt, t_new)
                ev_new = np.where(beyond, 0, ev_new)
            d_imp.loc[chosen, "time"] = t_new
            d_imp.loc[chosen, "event"] = ev_new

            cph = CoxPHFitter()
            cph.fit(d_imp[["time", "event", "arm_exp"]], duration_col="time", event_col="event")
            betas.append(float(cph.params_["arm_exp"]))
            vars_w.append(float(cph.standard_errors_["arm_exp"]) ** 2)

        # Rubin's rules pooling
        q_bar = float(np.mean(betas))
        u_bar = float(np.mean(vars_w))
        b_var = float(np.var(betas, ddof=1)) if M > 1 else 0.0
        t_var = u_bar + (1.0 + 1.0 / M) * b_var
        se_tot = math.sqrt(max(t_var, 1e-12))
        # Barnard-Rubin approximate normal/t CI (large df for M=100)
        z = abs(q_bar) / se_tot
        p_rubin = float(2.0 * (1.0 - stats.norm.cdf(z)))
        results.append({
            "lambda": float(lam),
            "hr": math.exp(q_bar),
            "ci_lo": math.exp(q_bar - 1.959964 * se_tot),
            "ci_hi": math.exp(q_bar + 1.959964 * se_tot),
            "p": p_rubin,
            "n_imputed_per_draw": int(n_capped),
        })

    # Compute interpolated tipping-point lambda* where ci_hi crosses 1.0 (for HR < 1 trials)
    lam_star = None
    if results and results[0]["hr"] < 1.0 and results[0]["ci_hi"] < 1.0:
        for i in range(1, len(results)):
            if results[i]["ci_hi"] >= 1.0:
                l0, l1 = results[i - 1]["lambda"], results[i]["lambda"]
                y0, y1 = math.log(results[i - 1]["ci_hi"]), math.log(results[i]["ci_hi"])
                lam_star = l0 + (0.0 - y0) * (l1 - l0) / max(y1 - y0, 1e-9)
                break
        if lam_star is None:
            lam_star = float(">3.0" if False else 3.01)  # sentinel >3.0

    return {
        "n_early_nonadmin_elig": int(n_elig_total),
        "n_capped": int(n_capped),
        "cap_frac": float(cap_frac),
        "weibull_shape": round(w_shape, 3),
        "weibull_scale": round(w_scale, 3),
        "grid": results,
        "lambda_star": round(lam_star, 3) if (lam_star is not None and lam_star <= 3.0) else None,
        "robust_gt3": bool(lam_star is not None and lam_star > 3.0),
    }


def analytic_tipping_point_trial(hr, se_loghr, f_excess_pp, cap_frac=1.0, f_cap_pp=None, inflate_variance=False):
    """
    Fixed-lambda hazard-mixture stress test for a trial-level HR.

    f is the experimental-arm fraction carrying a post-censoring hazard multiplier lambda.
    It is capped at 0.35 and, when f_cap_pp is supplied, at the observed experimental-arm
    non-administrative discontinuation rate. Negative imbalances (control-arm excess) contribute
    f = 0: control-arm withdrawal is not reassigned to the experimental arm.

    At a fixed lambda the sampling variance of the posted HR is shifted, not inflated.
    The previous between-imputation penalty is retained only when inflate_variance=True,
    as a labeled sensitivity, because lambda is a sensitivity parameter rather than a random draw.
    """
    if hr >= 1.0 or (math.log(hr) + 1.959964 * se_loghr) >= 0.0:
        return None  # Not statistically significant HR < 1 at baseline
    f_raw = max(0.0, float(f_excess_pp) / 100.0)
    if f_cap_pp is not None and np.isfinite(f_cap_pp):
        f_raw = min(f_raw, max(0.0, float(f_cap_pp) / 100.0))
    f = min(f_raw, 0.35) * cap_frac

    def upper_log_ci(lam):
        mult = 1.0 + f * (lam - 1.0)
        log_hr_adj = math.log(hr) + math.log(max(mult, 1e-6))
        if inflate_variance and f > 0:
            se_adj = se_loghr * math.sqrt(1.0 + 0.25 * f * ((lam - 1.0) ** 2) / max(mult, 1.0))
        else:
            se_adj = se_loghr
        return log_hr_adj + 1.959964 * se_adj, math.exp(log_hr_adj), math.exp(log_hr_adj + 1.959964 * se_adj)

    out = {"f_eff": round(f, 4)}
    for lam in (1.5, 2.0, 2.5, 3.0):
        u_log, hr_a, hi_a = upper_log_ci(lam)
        key = str(lam).replace(".", "p")
        out[f"hr_lam_{key}"] = round(hr_a, 4)
        out[f"hi95_lam_{key}"] = round(hi_a, 4)
        out[f"flipped_lam_{key}"] = bool(u_log >= 0.0)

    # Solve exact lambda* via bisection on [1.0, 10.0]
    if f < 1e-6:
        out["lambda_star"] = None
        out["robust_gt3"] = True
        return out
    u10, _, _ = upper_log_ci(10.0)
    if u10 < 0.0:
        out["lambda_star"] = None
        out["robust_gt3"] = True
        return out
    lo_l, hi_l = 1.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lo_l + hi_l)
        if upper_log_ci(mid)[0] >= 0.0:
            hi_l = mid
        else:
            lo_l = mid
    out["lambda_star"] = round(hi_l, 3)
    out["robust_gt3"] = bool(hi_l > 3.0)
    return out


def parse_esmo_hr(s):
    """Parse primary HR and 95% CI from ESMO-MCBS v2.0 text field like '0.641 (95% CI, 0.514 - 0.799)' or '0.58 (0.43 - 0.80)'."""
    if not s:
        return None, None, None
    txt = str(s).replace("·", ".").replace("–", "-").replace("−", "-")
    m = re.search(
        r"([0-9]+\.[0-9]+)\s*\(\s*(?:(?:95|96|97\.5|98|99)?%?\s*C[Il][,:\s]*)?([0-9]+\.[0-9]+)\s*[-to,]+\s*([0-9]+\.[0-9]+)\s*\)",
        txt,
        re.I,
    )
    if m:
        hr, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if 0.05 <= hr <= 5.0 and 0.01 < lo < hr < hi < 20.0:
            return hr, lo, hi
    return None, None, None


def parse_regulatory_status_and_date(s):
    """
    Parse official ESMO-MCBS v2.0 fdaApproval / emaApproval text into:
      (status, timestamp_or_None)
    where status is one of:
      'approved' (finalized with month-year date),
      'approved_nodate' (finalized, year-only or undated),
      'pending' (CHMP positive opinion awaiting EC decision, or FDA substantive review),
      'not_approved' (explicitly 'Not FDA/EMA approved' or 'Withdrawn by EMA' / 'withdrawal of applications'),
      'none' (empty).
    Explicitly avoids misclassifying 'Not FDA/EMA approved', withdrawn applications, or pending EC decisions.
    """
    if not s or not str(s).strip():
        return "none", None
    txt = str(s).strip().lower()
    if (
        txt.startswith("not ")
        or "withdrawn by ema" in txt
        or "withdrawal of application" in txt
    ):
        return "not_approved", None
    if "under substantive review" in txt:
        return "pending", None
    months = {
        "january": 1, "janaury": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
        "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    # Prefer finalized EC decision / EC approval date when present (handles variation-pending records with prior EC decision)
    ec_m = re.search(r"ec\.?\s*(?:decision|approval)\s+([a-z]+)\s+(20\d{2}|19\d{2})", txt)
    if ec_m and ec_m.group(1) in months:
        return "approved", pd.Timestamp(int(ec_m.group(2)), months[ec_m.group(1)], 15)
    # If pending appears WITHOUT a finalized EC decision/approval date, treat strictly as pending
    if "pending" in txt:
        return "pending", None
    for m in re.finditer(r"\b([a-z]+)\s+(20\d{2}|19\d{2})\b", txt):
        if m.group(1) in months:
            return "approved", pd.Timestamp(int(m.group(2)), months[m.group(1)], 15)
    if "positive recommendations" in txt:
        return "pending", None
    return "approved_nodate", None


def parse_month_year_date(s, reject_pending=True):
    """Backward-compatible wrapper returning parsed timestamp for finalized approvals."""
    st, dt = parse_regulatory_status_and_date(s)
    if reject_pending and st != "approved":
        return None
    return dt


def compute_icc_2_1(x, y):
    """Exact two-way random-effects absolute-agreement ICC(2,1) between paired measurements x and y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return None
    M = np.column_stack([x, y])
    k = 2
    grand = np.mean(M)
    row_means = np.mean(M, axis=1)
    col_means = np.mean(M, axis=0)
    ms_r = k * np.sum((row_means - grand) ** 2) / (n - 1)
    ms_c = n * np.sum((col_means - grand) ** 2) / (k - 1)
    ss_e = np.sum((M - row_means[:, None] - col_means[None, :] + grand) ** 2)
    ms_e = ss_e / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / denom) if denom > 0 else 1.0


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def ema_oncology_records(ema_raw):
    ema_onc = [
        r for r in ema_raw
        if r.get("category") == "Human" and (
            str(r.get("atc_code_human", "")).startswith(("L01", "L02"))
            or any(w in (str(r.get("therapeutic_area_mesh", "")) + " " + str(r.get("therapeutic_indication", ""))).lower()
                   for w in ["carcinoma", "neoplasm", "leukaemia", "lymphoma", "myeloma", "melanoma", "sarcoma", "tumour", "tumor", "cancer"])
        )
    ]
    return ema_onc


def write_ema_dispositions(ema_onc):
    """Keep each EPAR record in one status and count pathway flags independently."""
    statuses = Counter(r["medicine_status"] for r in ema_onc)
    other = {k: statuses[k] for k in ("Opinion", "Lapsed", "Revoked", "Expired")}
    groups = {k: statuses[k] for k in ("Authorised", "Withdrawn", "Application withdrawn", "Refused")}
    groups["Other"] = sum(other.values())
    if sum(groups.values()) != len(ema_onc):
        raise ValueError("Unclassified EMA disposition")
    flags = Counter((r.get("conditional_approval") == "Yes", r.get("accelerated_assessment") == "Yes")
                    for r in ema_onc)
    audit = {
        "n": len(ema_onc), "dispositions": groups, "other": other,
        "conditional_approval": flags[True, False] + flags[True, True],
        "accelerated_assessment": flags[False, True] + flags[True, True],
        "both_pathways": flags[True, True],
    }
    (RES_DIR / "ema_epar_dispositions.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main():
    print("=== Stage 1 Full Deterministic Meta-Epidemiology Pipeline (Study / study) ===")

    # --------------------------------------------------------------------------
    # LOAD RAW DATASETS
    # --------------------------------------------------------------------------
    with gzip.open(RAW_DIR / "primary/ctgov_phase3_neoplasms_2015plus_full_outcomes.json.gz", "rt", encoding="utf-8") as f:
        ct_raw = json.load(f)
    studies = ct_raw["studies"]
    esmo_raw = json.loads((RAW_DIR / "validation/esmo_mcbs_scorecards_official.json").read_text(encoding="utf-8"))
    with gzip.open(RAW_DIR / "validation/ema_epar_medicines_report.json.gz", "rt", encoding="utf-8") as f:
        ema_raw = json.load(f)["data"]
    with gzip.open(RAW_DIR / "validation/openfda_drugsfda_oncology_full.json.gz", "rt", encoding="utf-8") as f:
        fda_raw = json.load(f)["results"]

    esmo_by_nct = defaultdict(list)
    for rec in esmo_raw:
        nct = str(rec.get("nct") or "").strip().upper()
        if nct:
            esmo_by_nct[nct].append(rec)

    # --------------------------------------------------------------------------
    # MODULE 1 + MODULE 2 PARSING ACROSS ALL 1,599 CT.GOV PHASE III TRIALS
    # --------------------------------------------------------------------------
    pfs_out_re = re.compile(r"progression[- ]free survival|\bPFS\b|event[- ]free survival|\bEFS\b|disease[- ]free survival|\bDFS\b|recurrence[- ]free survival|\bRFS\b|relapse[- ]free survival", re.I)
    os_out_re = re.compile(r"overall survival|\bOS\b", re.I)
    xover_re = re.compile(r"\bcross[- ]?over\b|\bcrossed over\b|\ballowed to cross\b|\boptional crossover\b|\bswitch(?:ed|ing)? to (?:the )?(?:experimental|active|investigational|open[- ]label)", re.I)

    trial_rows = []
    for st in studies:
        ps = st.get("protocolSection", {})
        rs = st.get("resultsSection", {})
        idm = ps.get("identificationModule", {})
        stm = ps.get("statusModule", {})
        spm = ps.get("sponsorCollaboratorsModule", {})
        des = ps.get("designModule", {})
        di = des.get("designInfo", {})
        arm_mod = ps.get("armsInterventionsModule", {})
        arm_groups = arm_mod.get("armGroups", [])
        intvs = [i.get("name", "") for i in arm_mod.get("interventions", [])]
        intv_str = " | ".join(intvs)
        conds = ps.get("conditionsModule", {}).get("conditions", [])

        nct = idm.get("nctId", "")
        title = idm.get("briefTitle", "") or ""
        pcd = stm.get("primaryCompletionDateStruct", {}).get("date", "") or ""
        year_m = re.search(r"(20\d{2})", pcd)
        comp_year = int(year_m.group(1)) if year_m else None
        if comp_year is None:
            era = "Unknown"
        elif comp_year <= 2018:
            era = "2015-2018"
        elif comp_year <= 2021:
            era = "2019-2021"
        else:
            era = "2022-2026"

        alloc = di.get("allocation") or "NA"
        mask_raw = di.get("maskingInfo", {}).get("masking") or "UNKNOWN"
        if mask_raw == "NONE":
            mask_bin = "Open-Label"
        elif mask_raw in ("DOUBLE", "TRIPLE", "QUADRUPLE"):
            mask_bin = "Double/Multi-Blind"
        elif mask_raw == "SINGLE":
            mask_bin = "Single-Blind"
        else:
            mask_bin = "Unknown"

        sponsor_class = spm.get("leadSponsor", {}).get("class") or "OTHER"
        is_industry = (sponsor_class == "INDUSTRY")
        enrollment = des.get("enrollmentInfo", {}).get("count")

        prim_out = " | ".join(o.get("measure", "") for o in ps.get("outcomesModule", {}).get("primaryOutcomes", []))
        sec_out = " | ".join(o.get("measure", "") for o in ps.get("outcomesModule", {}).get("secondaryOutcomes", []))
        all_out = prim_out + " | " + sec_out
        has_pfs_proto = bool(pfs_out_re.search(all_out))
        has_os_proto = bool(os_out_re.search(all_out))
        has_dual_proto = has_pfs_proto and has_os_proto

        mod = classify_modality(intv_str)
        lineage = classify_tumor_lineage(conds)
        setting = classify_setting(title, " ".join(conds))

        # Crossover documentation detection (CT.gov protocol + flow periods + ESMO-MCBS)
        pf = rs.get("participantFlowModule", {})
        per_titles = " ".join(str(p.get("title", "")) for p in pf.get("periods", []))
        desc_blob = " ".join([
            str(ps.get("descriptionModule", {}).get("briefSummary", "")),
            str(ps.get("descriptionModule", {}).get("detailedDescription", "")),
            " ".join(str(a.get("description", "")) + " " + str(a.get("label", "")) for a in arm_groups),
            per_titles,
        ])
        esmo_recs = esmo_by_nct.get(nct, [])
        esmo_blob = " ".join(
            str(r.get(k, "")) for r in esmo_recs for k in ("earlyStoppingOrCrossover", "commentV2", "otherAdjustmentCommentsV2", "osHr", "lastUpdateComments")
        )
        has_crossover = bool(
            xover_re.search(desc_blob)
            or ("crossover" in per_titles.lower())
            or ("extension" in per_titles.lower())
            or any(r.get("earlyStoppingOrCrossover") for r in esmo_recs)
            or xover_re.search(esmo_blob)
        )

        # Participant flow arm-level discontinuation extraction (Period 0 = primary randomized treatment period)
        flow_groups = pf.get("groups", [])
        exp_fgs, ctrl_fgs, map_method = match_flow_groups_to_exp_ctrl(arm_groups, flow_groups)
        n_exp_start, n_ctrl_start = 0, 0
        counts_exp = Counter()
        counts_ctrl = Counter()
        has_ae_rep = False
        has_wd_rep = False
        has_ltfu_rep = False
        has_phys_rep = False

        periods = pf.get("periods", [])
        if exp_fgs and ctrl_fgs and periods:
            p0 = periods[0]
            # Find STARTED milestone
            for ms in p0.get("milestones", []):
                if str(ms.get("type", "")).upper() == "STARTED":
                    for ach in ms.get("achievements", []):
                        gid = ach.get("groupId")
                        val = parse_float(ach.get("numSubjects"))
                        if val is not None:
                            if gid in exp_fgs:
                                n_exp_start += int(val)
                            elif gid in ctrl_fgs:
                                n_ctrl_start += int(val)
                    break

            for dw in p0.get("dropWithdraws", []):
                cat = categorize_drop_reason(dw.get("type", ""))
                e_sum, c_sum = 0, 0
                for r in dw.get("reasons", []):
                    gid = r.get("groupId")
                    val = parse_float(r.get("numSubjects"))
                    if val is not None:
                        if gid in exp_fgs:
                            e_sum += int(val)
                        elif gid in ctrl_fgs:
                            c_sum += int(val)
                counts_exp[cat] += e_sum
                counts_ctrl[cat] += c_sum
                if cat == "ae":
                    has_ae_rep = True
                elif cat == "withdrawal":
                    has_wd_rep = True
                elif cat == "ltfu":
                    has_ltfu_rep = True
                elif cat == "physician_protocol":
                    has_phys_rep = True

        valid_flow = (n_exp_start >= 10 and n_ctrl_start >= 10)
        if valid_flow:
            # Cap arm-level rates cleanly at 100% (for edge cases where multiple sub-reasons sum slightly over)
            ae_exp = min(100.0, 100.0 * counts_exp["ae"] / n_exp_start) if has_ae_rep else np.nan
            ae_ctrl = min(100.0, 100.0 * counts_ctrl["ae"] / n_ctrl_start) if has_ae_rep else np.nan
            wd_exp = min(100.0, 100.0 * counts_exp["withdrawal"] / n_exp_start) if has_wd_rep else np.nan
            wd_ctrl = min(100.0, 100.0 * counts_ctrl["withdrawal"] / n_ctrl_start) if has_wd_rep else np.nan
            ltfu_exp = min(100.0, 100.0 * counts_exp["ltfu"] / n_exp_start) if has_ltfu_rep else np.nan
            ltfu_ctrl = min(100.0, 100.0 * counts_ctrl["ltfu"] / n_ctrl_start) if has_ltfu_rep else np.nan

            # Composite non-administrative informative-risk dropout: AE + Withdrawal + LTFU + Physician/Protocol
            has_any_nonadmin = (has_ae_rep or has_wd_rep or has_ltfu_rep or has_phys_rep)
            if has_any_nonadmin:
                na_exp_n = counts_exp["ae"] + counts_exp["withdrawal"] + counts_exp["ltfu"] + counts_exp["physician_protocol"]
                na_ctrl_n = counts_ctrl["ae"] + counts_ctrl["withdrawal"] + counts_ctrl["ltfu"] + counts_ctrl["physician_protocol"]
                na_exp = min(100.0, 100.0 * na_exp_n / n_exp_start)
                na_ctrl = min(100.0, 100.0 * na_ctrl_n / n_ctrl_start)
            else:
                na_exp = na_ctrl = np.nan
        else:
            ae_exp = ae_ctrl = wd_exp = wd_ctrl = ltfu_exp = ltfu_ctrl = na_exp = na_ctrl = np.nan

        # Outcome HR Extraction (Module 2). Paired analyses use a population-matched contrast.
        oms = rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        if alloc == "RANDOMIZED":
            pfs_cands = extract_hr_for_endpoint(oms, arm_groups, "pfs", return_all=True)
            os_cands = extract_hr_for_endpoint(oms, arm_groups, "os", return_all=True)
            pfs_hr_rec, os_hr_rec, pair_status = select_matched_hr_pair(pfs_cands, os_cands)
            pfs_best = pfs_cands[0] if pfs_cands else None
            os_best = os_cands[0] if os_cands else None
        else:
            pfs_hr_rec = os_hr_rec = pfs_best = os_best = None
            pair_status = "not_randomized"

        # ESMO-MCBS external HR linkage for parser validation
        esmo_pfs_hr = esmo_os_hr = np.nan
        esmo_score = None
        if esmo_recs:
            for er in esmo_recs:
                ph, _, _ = parse_esmo_hr(er.get("pfsHr") or er.get("dfsHr") or er.get("efsHr") or er.get("rfsHr"))
                oh, _, _ = parse_esmo_hr(er.get("osHr"))
                if ph is not None and np.isnan(esmo_pfs_hr):
                    esmo_pfs_hr = ph
                if oh is not None and np.isnan(esmo_os_hr):
                    esmo_os_hr = oh
                sc = er.get("finalNonCurativeScoreV2") or er.get("finalCurativeScoreV2")
                if sc and esmo_score is None:
                    esmo_score = str(sc)

        row = {
            "nctId": nct,
            "briefTitle": title[:160],
            "sponsor": spm.get("leadSponsor", {}).get("name", ""),
            "is_industry": is_industry,
            "comp_year": comp_year,
            "era": era,
            "allocation": alloc,
            "masking_raw": mask_raw,
            "masking_bin": mask_bin,
            "enrollment": enrollment,
            "modality": mod,
            "tumor_lineage": lineage,
            "setting": setting,
            "has_pfs_proto": has_pfs_proto,
            "has_os_proto": has_os_proto,
            "has_dual_proto": has_dual_proto,
            "has_crossover": has_crossover,
            "n_flow_groups": len(flow_groups),
            "flow_map_method": map_method,
            "valid_flow": valid_flow,
            "n_exp_start": n_exp_start,
            "n_ctrl_start": n_ctrl_start,
            "ae_exp_pct": ae_exp,
            "ae_ctrl_pct": ae_ctrl,
            "delta_ae_pp": (ae_exp - ae_ctrl) if (pd.notna(ae_exp) and pd.notna(ae_ctrl)) else np.nan,
            "wd_exp_pct": wd_exp,
            "wd_ctrl_pct": wd_ctrl,
            "delta_wd_pp": (wd_exp - wd_ctrl) if (pd.notna(wd_exp) and pd.notna(wd_ctrl)) else np.nan,
            "ltfu_exp_pct": ltfu_exp,
            "ltfu_ctrl_pct": ltfu_ctrl,
            "delta_ltfu_pp": (ltfu_exp - ltfu_ctrl) if (pd.notna(ltfu_exp) and pd.notna(ltfu_ctrl)) else np.nan,
            "nonadmin_exp_pct": na_exp,
            "nonadmin_ctrl_pct": na_ctrl,
            "delta_nonadmin_pp": (na_exp - na_ctrl) if (pd.notna(na_exp) and pd.notna(na_ctrl)) else np.nan,
            "abs_delta_nonadmin_pp": abs(na_exp - na_ctrl) if (pd.notna(na_exp) and pd.notna(na_ctrl)) else np.nan,
            "has_pfs_hr": pfs_hr_rec is not None,
            "pair_status": pair_status,
            "pfs_population": pfs_hr_rec["population"] if pfs_hr_rec else "",
            "os_population": os_hr_rec["population"] if os_hr_rec else "",
            "pfs_hr": pfs_hr_rec["hr"] if pfs_hr_rec else np.nan,
            "pfs_hr_best": pfs_best["hr"] if pfs_best else np.nan,
            "pfs_ci_lo": pfs_hr_rec["lo95"] if pfs_hr_rec else np.nan,
            "pfs_ci_hi": pfs_hr_rec["hi95"] if pfs_hr_rec else np.nan,
            "pfs_se": pfs_hr_rec["se_loghr"] if pfs_hr_rec else np.nan,
            "pfs_p": pfs_hr_rec["pval"] if pfs_hr_rec else np.nan,
            "pfs_med_exp": pfs_hr_rec["med_exp"] if pfs_hr_rec else np.nan,
            "pfs_med_ctrl": pfs_hr_rec["med_ctrl"] if pfs_hr_rec else np.nan,
            "pfs_inverted_fix": pfs_hr_rec["inverted_corrected"] if pfs_hr_rec else False,
            "has_os_hr": os_hr_rec is not None,
            "os_hr": os_hr_rec["hr"] if os_hr_rec else np.nan,
            "os_hr_best": os_best["hr"] if os_best else np.nan,
            "os_ci_lo": os_hr_rec["lo95"] if os_hr_rec else np.nan,
            "os_ci_hi": os_hr_rec["hi95"] if os_hr_rec else np.nan,
            "os_se": os_hr_rec["se_loghr"] if os_hr_rec else np.nan,
            "os_p": os_hr_rec["pval"] if os_hr_rec else np.nan,
            "os_med_exp": os_hr_rec["med_exp"] if os_hr_rec else np.nan,
            "os_med_ctrl": os_hr_rec["med_ctrl"] if os_hr_rec else np.nan,
            "os_inverted_fix": os_hr_rec["inverted_corrected"] if os_hr_rec else False,
            "in_esmo_mcbs": len(esmo_recs) > 0,
            "esmo_score": esmo_score,
            "esmo_pfs_hr": esmo_pfs_hr,
            "esmo_os_hr": esmo_os_hr,
        }
        trial_rows.append(row)

    df_all = pd.DataFrame(trial_rows)
    df_rand = df_all[df_all["allocation"] == "RANDOMIZED"].copy()
    df_dual = df_rand[df_rand["has_dual_proto"]].copy()

    print(f"Cohort counts: Total={len(df_all)} | Randomized={len(df_rand)} | Dual PFS/EFS+OS={len(df_dual)} (Enroll={int(df_dual['enrollment'].fillna(0).sum()):,})")
    print(f"  Mapped Exp/Ctrl Flow (Dual): {int(df_dual['valid_flow'].sum())} | With NonAdmin Dropout: {int(df_dual['delta_nonadmin_pp'].notna().sum())}")
    print(f"  Mapped Exp/Ctrl Flow (All Rand): {int(df_rand['valid_flow'].sum())} | With AE diff: {int(df_rand['delta_ae_pp'].notna().sum())} | With WD diff: {int(df_rand['delta_wd_pp'].notna().sum())}")

    # --------------------------------------------------------------------------
    # MODULE 1 STATISTICAL RESULTS: DIFFERENTIAL NON-ADMIN DROPOUT & CENSORING
    # --------------------------------------------------------------------------
    def summarize_dropout_group(sub_df):
        out = {
            "n_trials": int(len(sub_df)),
            "enrollment_total": int(sub_df["enrollment"].fillna(0).sum()),
            "enrollment_median": float(sub_df["enrollment"].median()) if len(sub_df) else None,
        }
        for col, prefix in [
            ("delta_ae_pp", "delta_ae"),
            ("delta_wd_pp", "delta_wd"),
            ("delta_ltfu_pp", "delta_ltfu"),
            ("delta_nonadmin_pp", "delta_nonadmin"),
            ("abs_delta_nonadmin_pp", "abs_delta_nonadmin"),
        ]:
            v = sub_df[col].dropna()
            out[f"{prefix}_n"] = int(len(v))
            if len(v):
                out[f"{prefix}_mean"] = round(float(v.mean()), 2)
                out[f"{prefix}_sd"] = round(float(v.std()), 2)
                out[f"{prefix}_median"] = round(float(v.median()), 2)
                out[f"{prefix}_iqr_lo"] = round(float(v.quantile(0.25)), 2)
                out[f"{prefix}_iqr_hi"] = round(float(v.quantile(0.75)), 2)
                if prefix == "abs_delta_nonadmin":
                    out["ge5pp_pct"] = round(float((v >= 5.0).mean() * 100.0), 1)
                    out["ge10pp_pct"] = round(float((v >= 10.0).mean() * 100.0), 1)
                if prefix == "delta_ae":
                    out["ae_exp_mean"] = round(float(sub_df.loc[v.index, "ae_exp_pct"].mean()), 2)
                    out["ae_ctrl_mean"] = round(float(sub_df.loc[v.index, "ae_ctrl_pct"].mean()), 2)
                if prefix == "delta_wd":
                    out["wd_exp_mean"] = round(float(sub_df.loc[v.index, "wd_exp_pct"].mean()), 2)
                    out["wd_ctrl_mean"] = round(float(sub_df.loc[v.index, "wd_ctrl_pct"].mean()), 2)
                    out["wd_ctrl_excess_pct"] = round(float((v < 0).mean() * 100.0), 1)
                    out["wd_ctrl_excess_ge3pp_pct"] = round(float((v <= -3.0).mean() * 100.0), 1)
        return out

    mod1 = {
        "cohort_flow": {
            "total_ctgov_phase3_neoplasms_2015plus_results": int(len(df_all)),
            "randomized_phase3": int(len(df_rand)),
            "randomized_enrollment_total": int(df_rand["enrollment"].fillna(0).sum()),
            "dual_pfs_os_randomized": int(len(df_dual)),
            "dual_pfs_os_enrollment_total": int(df_dual["enrollment"].fillna(0).sum()),
            "dual_open_label_n": int((df_dual["masking_bin"] == "Open-Label").sum()),
            "dual_open_label_pct": round(float((df_dual["masking_bin"] == "Open-Label").mean() * 100.0), 1),
            "dual_blinded_n": int((df_dual["masking_bin"] == "Double/Multi-Blind").sum()),
            "dual_blinded_pct": round(float((df_dual["masking_bin"] == "Double/Multi-Blind").mean() * 100.0), 1),
            "dual_mapped_exp_ctrl_flow_n": int(df_dual["valid_flow"].sum()),
            "dual_with_nonadmin_dropout_n": int(df_dual["delta_nonadmin_pp"].notna().sum()),
            "dual_with_ae_dropout_n": int(df_dual["delta_ae_pp"].notna().sum()),
            "dual_with_wd_dropout_n": int(df_dual["delta_wd_pp"].notna().sum()),
            "all_rand_mapped_exp_ctrl_flow_n": int(df_rand["valid_flow"].sum()),
            "all_rand_with_nonadmin_dropout_n": int(df_rand["delta_nonadmin_pp"].notna().sum()),
        },
        "dual_overall": summarize_dropout_group(df_dual),
        "all_rand_overall": summarize_dropout_group(df_rand),
        "dual_by_masking": {},
        "dual_by_modality": {},
        "dual_by_lineage": {},
        "dual_by_era": {},
        "dual_by_sponsor": {},
        "masking_tests_dual": {},
        "modality_kruskal_dual": {},
        "multivariable_ols_dual": {},
    }

    for k in ("Open-Label", "Double/Multi-Blind", "Single-Blind"):
        sub = df_dual[df_dual["masking_bin"] == k]
        if len(sub):
            mod1["dual_by_masking"][k] = summarize_dropout_group(sub)

    for k in ("ADC", "ICI", "Targeted/TKI", "Bispecific/CAR-T", "Cytotoxic/Endocrine/Other"):
        sub = df_dual[df_dual["modality"] == k]
        if len(sub):
            mod1["dual_by_modality"][k] = summarize_dropout_group(sub)

    for k, grp in df_dual.groupby("tumor_lineage"):
        mod1["dual_by_lineage"][str(k)] = summarize_dropout_group(grp)

    for k in ("2015-2018", "2019-2021", "2022-2026"):
        sub = df_dual[df_dual["era"] == k]
        if len(sub):
            mod1["dual_by_era"][k] = summarize_dropout_group(sub)

    for k, flag in [("Industry", True), ("Academic/Non-Industry", False)]:
        mod1["dual_by_sponsor"][k] = summarize_dropout_group(df_dual[df_dual["is_industry"] == flag])

    # Non-parametric tests: Open-Label vs Double/Multi-Blind in dual-endpoint RCTs
    ol = df_dual[df_dual["masking_bin"] == "Open-Label"]
    bl = df_dual[df_dual["masking_bin"] == "Double/Multi-Blind"]
    for col in ("delta_ae_pp", "delta_wd_pp", "delta_ltfu_pp", "delta_nonadmin_pp", "abs_delta_nonadmin_pp"):
        v1, v0 = ol[col].dropna(), bl[col].dropna()
        if len(v1) >= 5 and len(v0) >= 5:
            u_stat, p_u = stats.mannwhitneyu(v1, v0, alternative="two-sided")
            t_stat, p_t = stats.ttest_ind(v1, v0, equal_var=False)
            mod1["masking_tests_dual"][col] = {
                "ol_n": int(len(v1)), "bl_n": int(len(v0)),
                "ol_mean": round(float(v1.mean()), 2), "bl_mean": round(float(v0.mean()), 2),
                "ol_median": round(float(v1.median()), 2), "bl_median": round(float(v0.median()), 2),
                "diff_mean": round(float(v1.mean() - v0.mean()), 2),
                "mannwhitney_p": float(p_u), "welch_p": float(p_t),
            }
    # Chi-square / Fisher on |Delta NonAdmin| >= 5pp and Control-arm WD excess <= -3pp
    ol_na = ol["abs_delta_nonadmin_pp"].dropna()
    bl_na = bl["abs_delta_nonadmin_pp"].dropna()
    ct_5 = [[int((ol_na >= 5).sum()), int((ol_na < 5).sum())], [int((bl_na >= 5).sum()), int((bl_na < 5).sum())]]
    or_5, p_5 = stats.fisher_exact(ct_5)
    ol_wd = ol["delta_wd_pp"].dropna()
    bl_wd = bl["delta_wd_pp"].dropna()
    ct_wd = [[int((ol_wd <= -3).sum()), int((ol_wd > -3).sum())], [int((bl_wd <= -3).sum()), int((bl_wd > -3).sum())]]
    or_wd, p_wd = stats.fisher_exact(ct_wd)
    mod1["masking_tests_dual"]["abs_ge5pp_fisher"] = {"or": round(float(or_5), 2), "p": float(p_5), "table": ct_5}
    mod1["masking_tests_dual"]["ctrl_wd_excess_ge3pp_fisher"] = {"or": round(float(or_wd), 2), "p": float(p_wd), "table": ct_wd}

    # Kruskal-Wallis across modalities
    for col in ("delta_ae_pp", "delta_wd_pp", "abs_delta_nonadmin_pp"):
        groups = [df_dual[df_dual["modality"] == m][col].dropna().to_numpy() for m in ("ADC", "ICI", "Targeted/TKI", "Cytotoxic/Endocrine/Other")]
        groups = [g for g in groups if len(g) >= 5]
        if len(groups) >= 2:
            kw_h, kw_p = stats.kruskal(*groups)
            mod1["modality_kruskal_dual"][col] = {"H": round(float(kw_h), 2), "p": float(kw_p)}

    # Multivariable OLS with HC3 robust SEs predicting delta_wd_pp, delta_ae_pp, abs_delta_nonadmin_pp
    reg_rows = []
    for target in ("delta_wd_pp", "delta_ae_pp", "abs_delta_nonadmin_pp"):
        sub = df_dual[df_dual["masking_bin"].isin(["Open-Label", "Double/Multi-Blind"]) & df_dual[target].notna() & df_dual["enrollment"].notna()].copy()
        sub["is_open_label"] = (sub["masking_bin"] == "Open-Label").astype(float)
        sub["mod_adc"] = (sub["modality"] == "ADC").astype(float)
        sub["mod_ici"] = (sub["modality"] == "ICI").astype(float)
        sub["mod_tki"] = (sub["modality"] == "Targeted/TKI").astype(float)
        sub["ind"] = sub["is_industry"].astype(float)
        sub["log_n"] = np.log(sub["enrollment"].clip(lower=10))
        sub["yr_centered"] = (sub["comp_year"].fillna(2020) - 2020.0)
        X = sm.add_constant(sub[["is_open_label", "mod_adc", "mod_ici", "mod_tki", "ind", "log_n", "yr_centered"]])
        fit = sm.OLS(sub[target], X).fit(cov_type="HC3")
        mod1["multivariable_ols_dual"][target] = {
            "n": int(len(sub)),
            "r2": round(float(fit.rsquared), 4),
            "params": {
                k: {
                    "beta": round(float(fit.params[k]), 3),
                    "se": round(float(fit.bse[k]), 3),
                    "ci_lo": round(float(fit.conf_int().loc[k, 0]), 3),
                    "ci_hi": round(float(fit.conf_int().loc[k, 1]), 3),
                    "p": float(fit.pvalues[k]),
                }
                for k in fit.params.index
            },
        }
        for k in fit.params.index:
            reg_rows.append({
                "Outcome": target, "Predictor": k, "N": int(len(sub)),
                "Beta_pp": round(float(fit.params[k]), 3), "SE_HC3": round(float(fit.bse[k]), 3),
                "CI_95_Low": round(float(fit.conf_int().loc[k, 0]), 3), "CI_95_High": round(float(fit.conf_int().loc[k, 1]), 3),
                "P_value": float(fit.pvalues[k]),
            })
    pd.DataFrame(reg_rows).to_csv(TAB_DIR / "TableS2_Multivariable_Regression_Dropout.csv", index=False)

    # 2-arm-only sensitivity check for Module 1
    df_dual_2arm = df_dual[df_dual["n_flow_groups"] == 2]
    ol2 = df_dual_2arm[df_dual_2arm["masking_bin"] == "Open-Label"]["delta_wd_pp"].dropna()
    bl2 = df_dual_2arm[df_dual_2arm["masking_bin"] == "Double/Multi-Blind"]["delta_wd_pp"].dropna()
    mod1["two_arm_only_sensitivity"] = {
        "n_dual_2arm": int(len(df_dual_2arm)),
        "ol_wd_mean": round(float(ol2.mean()), 2) if len(ol2) else None,
        "bl_wd_mean": round(float(bl2.mean()), 2) if len(bl2) else None,
        "wd_mannwhitney_p": float(stats.mannwhitneyu(ol2, bl2)[1]) if (len(ol2) >= 5 and len(bl2) >= 5) else None,
    }

    print("\n--- Module 1 Summary ---")
    print("  Open-Label vs Blinded delta_wd_pp:", mod1["masking_tests_dual"].get("delta_wd_pp"))
    print("  Open-Label vs Blinded delta_ae_pp:", mod1["masking_tests_dual"].get("delta_ae_pp"))
    print("  Open-Label vs Blinded abs_delta_nonadmin_pp:", mod1["masking_tests_dual"].get("abs_delta_nonadmin_pp"))

    # --------------------------------------------------------------------------
    # MODULE 2: PAIRED PFS/EFS & OS HR ATTENUATION (RHR), META-REGRESSION, 2x2 MATRIX
    # --------------------------------------------------------------------------
    df_paired = df_rand[df_rand["has_pfs_hr"] & df_rand["has_os_hr"]].copy()
    df_paired["log_hr_pfs"] = np.log(df_paired["pfs_hr"])
    df_paired["log_hr_os"] = np.log(df_paired["os_hr"])
    df_paired["rhr"] = df_paired["os_hr"] / df_paired["pfs_hr"]
    df_paired["log_rhr"] = df_paired["log_hr_os"] - df_paired["log_hr_pfs"]
    # Within-trial correlation rho = 0.5 primary (sensitivity rho = 0.0, 0.3, 0.7)
    for rho in (0.0, 0.3, 0.5, 0.7):
        col_se = f"se_log_rhr_r{int(rho*10)}"
        df_paired[col_se] = np.sqrt(np.maximum(
            df_paired["pfs_se"] ** 2 + df_paired["os_se"] ** 2 - 2.0 * rho * df_paired["pfs_se"] * df_paired["os_se"],
            1e-6,
        ))
    df_paired["se_log_rhr"] = df_paired["se_log_rhr_r5"]
    df_paired["pfs_sig_pos"] = (df_paired["pfs_hr"] < 1.0) & (df_paired["pfs_ci_hi"] < 1.0)
    df_paired["os_sig_pos"] = (df_paired["os_hr"] < 1.0) & (df_paired["os_ci_hi"] < 1.0)

    # External Parser Concordance Audit: CT.gov parsed HR vs official ESMO-MCBS v2.0 HR
    val_pfs = df_rand[df_rand["pfs_hr_best"].notna() & df_rand["esmo_pfs_hr"].notna()].copy()
    val_os = df_rand[df_rand["os_hr_best"].notna() & df_rand["esmo_os_hr"].notna()].copy()
    parser_audit = {
        "pfs_overlap_n": int(len(val_pfs)),
        "pfs_pearson_r": round(float(stats.pearsonr(np.log(val_pfs["pfs_hr_best"]), np.log(val_pfs["esmo_pfs_hr"]))[0]), 4) if len(val_pfs) >= 5 else None,
        "pfs_icc": round(compute_icc_2_1(np.log(val_pfs["pfs_hr_best"]), np.log(val_pfs["esmo_pfs_hr"])), 4) if len(val_pfs) >= 5 else None,
        "pfs_median_abs_diff": round(float(np.abs(val_pfs["pfs_hr_best"] - val_pfs["esmo_pfs_hr"]).median()), 4) if len(val_pfs) else None,
        "pfs_within_0p05_pct": round(float((np.round(np.abs(val_pfs["pfs_hr_best"] - val_pfs["esmo_pfs_hr"]), 8) <= 0.05).mean() * 100.0), 1) if len(val_pfs) else None,
        "os_overlap_n": int(len(val_os)),
        "os_pearson_r": round(float(stats.pearsonr(np.log(val_os["os_hr_best"]), np.log(val_os["esmo_os_hr"]))[0]), 4) if len(val_os) >= 5 else None,
        "os_icc": round(compute_icc_2_1(np.log(val_os["os_hr_best"]), np.log(val_os["esmo_os_hr"])), 4) if len(val_os) >= 5 else None,
        "os_median_abs_diff": round(float(np.abs(val_os["os_hr_best"] - val_os["esmo_os_hr"]).median()), 4) if len(val_os) else None,
        "os_within_0p05_pct": round(float((np.round(np.abs(val_os["os_hr_best"] - val_os["esmo_os_hr"]), 8) <= 0.05).mean() * 100.0), 1) if len(val_os) else None,
    }
    print("\n--- Parser External Concordance vs ESMO-MCBS v2.0 ---")
    print(" ", parser_audit)

    # Stratified RHR and Weighted Surrogate Regression
    df_pos = df_paired[df_paired["pfs_sig_pos"]].copy()
    w_iv_all = 1.0 / (df_paired["os_se"] ** 2)

    mod2 = {
        "n_pfs_hr_trials": int(df_rand["has_pfs_hr"].sum()),
        "n_os_hr_trials": int(df_rand["has_os_hr"].sum()),
        "n_paired_hr_trials": int(len(df_paired)),
        "paired_total_enrollment": int(df_paired["enrollment"].fillna(0).sum()),
        "n_pfs_sig_pos": int(len(df_pos)),
        "n_pfs_sig_with_os_sig": int(df_pos["os_sig_pos"].sum()),
        "os_confirmation_rate_among_pos_pfs_pct": round(float(df_pos["os_sig_pos"].mean() * 100.0), 1) if len(df_pos) else None,
        "parser_concordance_vs_esmo": parser_audit,
        "pooled_rhr_all_paired": dersimonian_laird(df_paired["log_rhr"], df_paired["se_log_rhr"]),
        "pooled_rhr_pos_pfs": dersimonian_laird(df_pos["log_rhr"], df_pos["se_log_rhr"]),
        "pooled_rhr_rho_sensitivity": {
            f"rho_{r}": dersimonian_laird(df_pos["log_rhr"], df_pos[f"se_log_rhr_r{int(r*10)}"])
            for r in (0.0, 0.3, 0.5, 0.7)
        },
        "pooled_rhr_pos_by_masking": {},
        "pooled_rhr_all_by_masking": {},
        "pooled_rhr_pos_by_modality": {},
        "pooled_rhr_all_by_modality": {},
        "pooled_rhr_pos_by_setting": {},
        "pooled_rhr_pos_by_dropout_imbalance": {},
        "surrogate_regression_all": weighted_surrogate_regression(df_paired["log_hr_pfs"], df_paired["log_hr_os"], w_iv_all),
        "surrogate_regression_enrollment_weighted": weighted_surrogate_regression(df_paired["log_hr_pfs"], df_paired["log_hr_os"], df_paired["enrollment"].fillna(100)),
        "surrogate_regression_by_masking": {},
        "surrogate_regression_by_modality": {},
        "surrogate_regression_by_dropout": {},
        "two_by_two_censoring_x_crossover": {},
        "meta_regression_rhr_predictors": {},
    }

    for k in ("Open-Label", "Double/Multi-Blind"):
        sp = df_pos[df_pos["masking_bin"] == k]
        sa = df_paired[df_paired["masking_bin"] == k]
        mod2["pooled_rhr_pos_by_masking"][k] = dersimonian_laird(sp["log_rhr"], sp["se_log_rhr"])
        mod2["pooled_rhr_pos_by_masking"][k]["os_confirmed_pct"] = round(float(sp["os_sig_pos"].mean() * 100.0), 1) if len(sp) else None
        mod2["pooled_rhr_all_by_masking"][k] = dersimonian_laird(sa["log_rhr"], sa["se_log_rhr"])
        mod2["surrogate_regression_by_masking"][k] = weighted_surrogate_regression(sa["log_hr_pfs"], sa["log_hr_os"], 1.0 / (sa["os_se"] ** 2))

    # Interaction test: Open-Label vs Blinded RHR difference among positive PFS trials
    r_ol = mod2["pooled_rhr_pos_by_masking"]["Open-Label"]
    r_bl = mod2["pooled_rhr_pos_by_masking"]["Double/Multi-Blind"]
    if r_ol and r_bl:
        diff_log = r_ol["est_log"] - r_bl["est_log"]
        se_diff = math.sqrt(r_ol["se_log"] ** 2 + r_bl["se_log"] ** 2)
        mod2["pos_rhr_masking_interaction"] = {
            "ratio_ol_vs_bl": round(math.exp(diff_log), 3),
            "ci_lo": round(math.exp(diff_log - 1.959964 * se_diff), 3),
            "ci_hi": round(math.exp(diff_log + 1.959964 * se_diff), 3),
            "p": float(2.0 * (1.0 - stats.norm.cdf(abs(diff_log) / se_diff))),
        }

    for k in ("ADC", "ICI", "Targeted/TKI", "Bispecific/CAR-T", "Cytotoxic/Endocrine/Other"):
        sp = df_pos[df_pos["modality"] == k]
        sa = df_paired[df_paired["modality"] == k]
        if len(sp) >= 2:
            d_r = dersimonian_laird(sp["log_rhr"], sp["se_log_rhr"])
            d_r["os_confirmed_pct"] = round(float(sp["os_sig_pos"].mean() * 100.0), 1)
            d_r["pfs_hr_geom_mean"] = round(math.exp(float(sp["log_hr_pfs"].mean())), 3)
            d_r["os_hr_geom_mean"] = round(math.exp(float(sp["log_hr_os"].mean())), 3)
            mod2["pooled_rhr_pos_by_modality"][k] = d_r
        if len(sa) >= 2:
            mod2["pooled_rhr_all_by_modality"][k] = dersimonian_laird(sa["log_rhr"], sa["se_log_rhr"])
        if len(sa) >= 8:
            mod2["surrogate_regression_by_modality"][k] = weighted_surrogate_regression(sa["log_hr_pfs"], sa["log_hr_os"], 1.0 / (sa["os_se"] ** 2))

    for k in ("Advanced/Metastatic", "Early/Curative"):
        sp = df_pos[df_pos["setting"] == k]
        if len(sp) >= 3:
            d_r = dersimonian_laird(sp["log_rhr"], sp["se_log_rhr"])
            d_r["os_confirmed_pct"] = round(float(sp["os_sig_pos"].mean() * 100.0), 1)
            mod2["pooled_rhr_pos_by_setting"][k] = d_r

    # High (>=5pp) vs Low (<5pp) Non-Admin Dropout Imbalance
    for label, cond in [("High_Imbalance_ge5pp", df_pos["abs_delta_nonadmin_pp"] >= 5.0), ("Low_Imbalance_lt5pp", df_pos["abs_delta_nonadmin_pp"] < 5.0)]:
        sp = df_pos[cond]
        if len(sp) >= 3:
            d_r = dersimonian_laird(sp["log_rhr"], sp["se_log_rhr"])
            d_r["os_confirmed_pct"] = round(float(sp["os_sig_pos"].mean() * 100.0), 1)
            mod2["pooled_rhr_pos_by_dropout_imbalance"][label] = d_r
    for label, cond in [("High_Imbalance_ge5pp", df_paired["abs_delta_nonadmin_pp"] >= 5.0), ("Low_Imbalance_lt5pp", df_paired["abs_delta_nonadmin_pp"] < 5.0)]:
        sa = df_paired[cond]
        if len(sa) >= 8:
            mod2["surrogate_regression_by_dropout"][label] = weighted_surrogate_regression(sa["log_hr_pfs"], sa["log_hr_os"], 1.0 / (sa["os_se"] ** 2))

    # 2x2 Decoupling Matrix: Dropout Imbalance (<5pp vs >=5pp) x Crossover (No vs Documented)
    df_2x2 = df_paired[df_paired["abs_delta_nonadmin_pp"].notna()].copy()
    df_2x2["high_imbal"] = df_2x2["abs_delta_nonadmin_pp"] >= 5.0
    mat_rows = []
    for hi_flag, hi_lbl in [(False, "Low Dropout Imbalance (<5 pp)"), (True, "High Dropout Imbalance (>=5 pp)")]:
        for xo_flag, xo_lbl in [(False, "No Documented Crossover"), (True, "Documented Crossover")]:
            sub_all = df_2x2[(df_2x2["high_imbal"] == hi_flag) & (df_2x2["has_crossover"] == xo_flag)]
            sub_pos = sub_all[sub_all["pfs_sig_pos"]]
            rhr_all = dersimonian_laird(sub_all["log_rhr"], sub_all["se_log_rhr"]) if len(sub_all) >= 2 else None
            rhr_pos = dersimonian_laird(sub_pos["log_rhr"], sub_pos["se_log_rhr"]) if len(sub_pos) >= 2 else None
            reg_all = weighted_surrogate_regression(sub_all["log_hr_pfs"], sub_all["log_hr_os"], 1.0 / (sub_all["os_se"] ** 2)) if len(sub_all) >= 6 else None
            key = f"{'HighImbal' if hi_flag else 'LowImbal'}_{'Crossover' if xo_flag else 'NoCrossover'}"
            mod2["two_by_two_censoring_x_crossover"][key] = {
                "imbalance_stratum": hi_lbl,
                "crossover_stratum": xo_lbl,
                "n_all": int(len(sub_all)),
                "n_pos_pfs": int(len(sub_pos)),
                "os_confirmed_pct": round(float(sub_pos["os_sig_pos"].mean() * 100.0), 1) if len(sub_pos) else None,
                "rhr_all": rhr_all,
                "rhr_pos": rhr_pos,
                "weighted_r2": reg_all["weighted_r2"] if reg_all else None,
                "ste_hr_pfs": reg_all["ste_hr_pfs"] if reg_all else None,
            }
            mat_rows.append({
                "Dropout_Imbalance": hi_lbl,
                "Crossover_Status": xo_lbl,
                "N_Paired_Trials": int(len(sub_all)),
                "N_PFS_Positive": int(len(sub_pos)),
                "OS_Confirmed_Pct": round(float(sub_pos["os_sig_pos"].mean() * 100.0), 1) if len(sub_pos) else None,
                "Pooled_RHR_PosPFS": round(rhr_pos["est"], 3) if rhr_pos else None,
                "RHR_95CI": f"{rhr_pos['ci_lo']:.3f}-{rhr_pos['ci_hi']:.3f}" if rhr_pos else "",
                "Weighted_R2": reg_all["weighted_r2"] if reg_all else None,
                "STE_HR_PFS": reg_all["ste_hr_pfs"] if reg_all else None,
            })
    pd.DataFrame(mat_rows).to_csv(TAB_DIR / "TableS4_TwoByTwo_Censoring_Crossover_Matrix.csv", index=False)

    # High vs Low Dropout Imbalance RHR z-tests (Overall PFS-positive & Strictly within No-Crossover)
    def rhr_ztest(d1, d0):
        if not d1 or not d0:
            return None
        diff = d1["est_log"] - d0["est_log"]
        se = math.sqrt(d1["se_log"] ** 2 + d0["se_log"] ** 2)
        return {
            "ratio": round(math.exp(diff), 3),
            "ci_lo": round(math.exp(diff - 1.959964 * se), 3),
            "ci_hi": round(math.exp(diff + 1.959964 * se), 3),
            "p": float(2.0 * (1.0 - stats.norm.cdf(abs(diff) / se))),
        }

    mod2["high_vs_low_imbal_rhr_all_pos_test"] = rhr_ztest(
        mod2["pooled_rhr_pos_by_dropout_imbalance"].get("High_Imbalance_ge5pp"),
        mod2["pooled_rhr_pos_by_dropout_imbalance"].get("Low_Imbalance_lt5pp"),
    )
    mod2["high_vs_low_imbal_rhr_nocrossover_test"] = rhr_ztest(
        mod2["two_by_two_censoring_x_crossover"]["HighImbal_NoCrossover"]["rhr_pos"],
        mod2["two_by_two_censoring_x_crossover"]["LowImbal_NoCrossover"]["rhr_pos"],
    )

    # Primary attenuation model: all paired trials, no significance filter, and no log(HR_PFS)
    # covariate. log(RHR) already contains log(HR_PFS), so conditioning on it is mathematical coupling.
    # The historical PFS-positive model that included log(HR_PFS) is retained only as a sensitivity.
    mod2["pair_status_counts"] = {str(k): int(v) for k, v in df_paired["pair_status"].value_counts().items()}

    def _prep_mr(df_src, include_log_pfs):
        d = df_src[df_src["abs_delta_nonadmin_pp"].notna() & df_src["masking_bin"].isin(["Open-Label", "Double/Multi-Blind"])].copy()
        d = d[np.isfinite(d["log_rhr"]) & np.isfinite(d["se_log_rhr"]) & (d["se_log_rhr"] > 0)]
        d["high_imbal_10pp"] = d["abs_delta_nonadmin_pp"] / 10.0
        d["is_open_label"] = (d["masking_bin"] == "Open-Label").astype(float)
        d["has_xover"] = d["has_crossover"].astype(float)
        d["mod_tki"] = (d["modality"] == "Targeted/TKI").astype(float)
        d["mod_ici"] = (d["modality"] == "ICI").astype(float)
        d["mod_adc"] = (d["modality"] == "ADC").astype(float)
        cols = ["high_imbal_10pp", "is_open_label", "has_xover", "mod_tki", "mod_ici", "mod_adc"]
        if include_log_pfs:
            cols = cols + ["log_hr_pfs"]
        return d, cols

    def _pack_wls(fit, n, include_log_pfs):
        return {
            "n": int(n),
            "r2": round(float(fit.rsquared), 4),
            "include_log_hr_pfs": bool(include_log_pfs),
            "predictors": {
                k: {
                    "beta_log_rhr": round(float(fit.params[k]), 4),
                    "exp_ratio": round(math.exp(float(fit.params[k])), 3),
                    "ci_lo": round(math.exp(float(fit.conf_int().loc[k, 0])), 3),
                    "ci_hi": round(math.exp(float(fit.conf_int().loc[k, 1])), 3),
                    "p": float(fit.pvalues[k]),
                }
                for k in fit.params.index
            },
        }

    def _fit_mr(df_src, include_log_pfs):
        d, cols = _prep_mr(df_src, include_log_pfs)
        if len(d) < 20:
            return None, None, None
        X = sm.add_constant(d[cols], has_constant="add")
        fit = sm.WLS(d["log_rhr"].to_numpy(), X, weights=(1.0 / (d["se_log_rhr"] ** 2)).to_numpy()).fit()
        return _pack_wls(fit, len(d), include_log_pfs), fit, d

    primary_pack, primary_fit, primary_d = _fit_mr(df_paired, include_log_pfs=False)
    legacy_pack, legacy_fit, legacy_d = _fit_mr(df_pos, include_log_pfs=True)
    uncoupled_pos_pack, _, _ = _fit_mr(df_pos, include_log_pfs=False)
    unfiltered_coupled_pack, _, _ = _fit_mr(df_paired, include_log_pfs=True)
    mod2["meta_regression_rhr_predictors"] = primary_pack
    mod2["meta_regression_primary_definition"] = (
        "All paired trials with flow data; outcome log(RHR); predictors are discontinuation "
        "imbalance per 10 percentage points, open-label masking, documented crossover, and modality. "
        "log(HR_PFS) is omitted because it is a component of log(RHR)."
    )

    sens = {
        "pfs_positive_uncoupled": uncoupled_pos_pack,
        "pfs_positive_coupled_with_log_hr_pfs": legacy_pack,
        "all_paired_coupled_with_log_hr_pfs": unfiltered_coupled_pack,
    }
    if legacy_d is not None and (legacy_d["nctId"] == "NCT01057810").any():
        sens["pfs_positive_coupled_excluding_NCT01057810"] = _fit_mr(
            df_pos[df_pos["nctId"] != "NCT01057810"], include_log_pfs=True
        )[0]
    if primary_fit is not None and primary_d is not None:
        # Exact whitened-OLS influence diagnostics (DFBETAS & Cook's distance) for WLS
        d_infl = primary_d.reset_index(drop=True)
        _, p_cols = _prep_mr(df_paired, include_log_pfs=False)
        Xw = sm.add_constant(d_infl[p_cols], has_constant="add").to_numpy(dtype=float)
        yw = d_infl["log_rhr"].to_numpy(dtype=float)
        sw = 1.0 / d_infl["se_log_rhr"].to_numpy(dtype=float)
        ols_whitened = sm.OLS(yw * sw, Xw * sw[:, None]).fit()
        infl = ols_whitened.get_influence()
        imbal_col_idx = list(primary_fit.params.index).index("high_imbal_10pp")
        dfb = np.asarray(infl.dfbetas)[:, imbal_col_idx]
        cooks = np.asarray(infl.cooks_distance[0])
        top3 = np.argsort(np.abs(dfb))[::-1][:3]
        top_list = []
        for idx_i in top3:
            tid = str(d_infl.iloc[int(idx_i)]["nctId"])
            loo_pack, _, _ = _fit_mr(df_paired[df_paired["nctId"] != tid], include_log_pfs=False)
            top_list.append({
                "nctId": tid,
                "dfbeta_imbalance": round(float(dfb[int(idx_i)]), 4),
                "cooks_d": round(float(cooks[int(idx_i)]), 4),
                "abs_imbal_pp": round(float(d_infl.iloc[int(idx_i)]["abs_delta_nonadmin_pp"]), 1),
                "loo_imbal_exp_ratio": loo_pack["predictors"]["high_imbal_10pp"]["exp_ratio"],
                "loo_imbal_ci_lo": loo_pack["predictors"]["high_imbal_10pp"]["ci_lo"],
                "loo_imbal_ci_hi": loo_pack["predictors"]["high_imbal_10pp"]["ci_hi"],
                "loo_imbal_p": loo_pack["predictors"]["high_imbal_10pp"]["p"],
            })
        sens["primary_leave_most_influential_trial"] = {
            "most_influential": top_list[0],
            "top3_influential_trials": top_list,
        }
        loto = {}
        for lin in sorted(primary_d["tumor_lineage"].dropna().unique()):
            sub = df_paired[df_paired["tumor_lineage"] != lin]
            packed, _, _ = _fit_mr(sub, include_log_pfs=False)
            reg = weighted_surrogate_regression(sub["log_hr_pfs"], sub["log_hr_os"], 1.0 / (sub["os_se"] ** 2))
            if packed:
                loto[str(lin)] = {
                    "n": packed["n"],
                    "imbalance_exp_ratio": packed["predictors"]["high_imbal_10pp"]["exp_ratio"],
                    "imbalance_p": packed["predictors"]["high_imbal_10pp"]["p"],
                    "weighted_r2": None if reg is None else reg["weighted_r2"],
                }
        sens["leave_one_tumour_type_out"] = loto

    def _simex_os(df_src, n_boot=200, B=12):
        d, _ = _prep_mr(df_src, include_log_pfs=False)
        d = d[np.isfinite(d["log_hr_pfs"]) & np.isfinite(d["log_hr_os"]) & np.isfinite(d["pfs_se"]) & np.isfinite(d["os_se"]) & (d["os_se"] > 0) & (d["pfs_se"] > 0)].copy()
        if len(d) < 30:
            return None
        zcols = ["high_imbal_10pp", "is_open_label", "has_xover"]
        y = d["log_hr_os"].to_numpy()
        x = d["log_hr_pfs"].to_numpy()
        se_x = d["pfs_se"].to_numpy()
        Z = d[zcols].to_numpy()
        w = 1.0 / (d["os_se"].to_numpy() ** 2)
        names = ["const", "log_hr_pfs"] + zcols

        def _coef(x_use, y_use, Z_use, w_use):
            X = np.column_stack([np.ones(len(y_use)), x_use, Z_use])
            fit = sm.WLS(y_use, X, weights=w_use).fit()
            return np.asarray(fit.params, dtype=float)

        phis = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        naive = _coef(x, y, Z, w)
        simex_rng = np.random.default_rng(SEED + 17)

        def _simex_point(x_obs, y_obs, Z_obs, w_obs, se_obs, rng):
            grid = []
            for phi in phis:
                acc = np.zeros(len(names))
                draws = 1 if phi == 0 else B
                for _b in range(draws):
                    x_s = x_obs if phi == 0 else x_obs + rng.normal(0.0, 1.0, size=len(x_obs)) * se_obs * math.sqrt(phi)
                    acc += _coef(x_s, y_obs, Z_obs, w_obs)
                grid.append(acc / draws)
            grid = np.vstack(grid)
            extrap = []
            for j in range(grid.shape[1]):
                quad = np.polyfit(phis, grid[:, j], 2)
                extrap.append(float(np.polyval(quad, -1.0)))
            return np.asarray(extrap)

        point = _simex_point(x, y, Z, w, se_x, simex_rng)
        boots = []
        for _i in range(n_boot):
            idx = simex_rng.integers(0, len(y), size=len(y))
            try:
                boots.append(_simex_point(x[idx], y[idx], Z[idx], w[idx], se_x[idx], simex_rng))
            except Exception:
                continue
        boots = np.vstack(boots) if boots else np.empty((0, len(names)))

        def _term(j):
            est = float(point[j])
            if len(boots):
                lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
                se = float(np.std(boots[:, j], ddof=1))
                p = float(2 * (1 - stats.norm.cdf(abs(est) / se))) if se > 0 else 1.0
            else:
                lo = hi = p = None
            return {
                "beta": round(est, 4),
                "exp_ratio": round(math.exp(est), 3),
                "ci_lo": None if lo is None else round(math.exp(float(lo)), 3),
                "ci_hi": None if hi is None else round(math.exp(float(hi)), 3),
                "p": p,
                "naive_wls_exp_ratio": round(math.exp(float(naive[j])), 3),
            }

        return {
            "n": int(len(d)),
            "model": "SIMEX WLS of log(HR_OS) on log(HR_PFS), imbalance per 10 pp, open-label masking, and documented crossover",
            "terms": {names[j]: _term(j) for j in range(len(names))},
        }

    sens["simex_measurement_error_model"] = _simex_os(df_paired)
    # Bivariate random-effects measurement-error surrogacy model (incorporating within-trial covariance)
    biv_me = {
        "overall_rho0p5": bivariate_re_surrogacy(df_paired["log_hr_pfs"], df_paired["log_hr_os"], df_paired["pfs_se"], df_paired["os_se"], rho_w=0.5),
        "overall_by_rho": {
            f"rho_{r}": bivariate_re_surrogacy(df_paired["log_hr_pfs"], df_paired["log_hr_os"], df_paired["pfs_se"], df_paired["os_se"], rho_w=r, n_boot=100)
            for r in (0.0, 0.3, 0.5, 0.7)
        },
        "by_masking": {
            k: bivariate_re_surrogacy(
                df_paired.loc[df_paired["masking_bin"] == k, "log_hr_pfs"],
                df_paired.loc[df_paired["masking_bin"] == k, "log_hr_os"],
                df_paired.loc[df_paired["masking_bin"] == k, "pfs_se"],
                df_paired.loc[df_paired["masking_bin"] == k, "os_se"],
                rho_w=0.5,
            )
            for k in ("Open-Label", "Double/Multi-Blind")
        },
    }
    biv_me["by_masking_by_rho"] = {}
    for r in (0.0, 0.3, 0.5, 0.7):
        ol_biv = bivariate_re_surrogacy(
            df_paired.loc[df_paired["masking_bin"] == "Open-Label", "log_hr_pfs"],
            df_paired.loc[df_paired["masking_bin"] == "Open-Label", "log_hr_os"],
            df_paired.loc[df_paired["masking_bin"] == "Open-Label", "pfs_se"],
            df_paired.loc[df_paired["masking_bin"] == "Open-Label", "os_se"],
            rho_w=r,
            n_boot=0,
        )
        bl_biv = bivariate_re_surrogacy(
            df_paired.loc[df_paired["masking_bin"] == "Double/Multi-Blind", "log_hr_pfs"],
            df_paired.loc[df_paired["masking_bin"] == "Double/Multi-Blind", "log_hr_os"],
            df_paired.loc[df_paired["masking_bin"] == "Double/Multi-Blind", "pfs_se"],
            df_paired.loc[df_paired["masking_bin"] == "Double/Multi-Blind", "os_se"],
            rho_w=r,
            n_boot=0,
        )
        biv_me["by_masking_by_rho"][f"rho_{r}"] = {
            "open_label_r2_me": ol_biv["r2_trial_me"],
            "blinded_r2_me": bl_biv["r2_trial_me"],
            "gap_blinded_minus_openlabel": round(bl_biv["r2_trial_me"] - ol_biv["r2_trial_me"], 4),
        }
    mod2["bivariate_measurement_error_surrogacy"] = biv_me

    # Formal masking-by-surrogate slope interaction (WLS + HC3) & weighted R2 difference bootstrap
    sub_int = df_paired[df_paired["masking_bin"].isin(["Open-Label", "Double/Multi-Blind"])].copy()
    sub_int["is_ol"] = (sub_int["masking_bin"] == "Open-Label").astype(float)
    sub_int["inter"] = sub_int["log_hr_pfs"] * sub_int["is_ol"]
    X_int = sm.add_constant(sub_int[["log_hr_pfs", "is_ol", "inter"]], has_constant="add")
    w_int = 1.0 / (sub_int["os_se"].to_numpy(dtype=float) ** 2)
    fit_int_std = sm.WLS(sub_int["log_hr_os"].to_numpy(dtype=float), X_int, weights=w_int).fit()
    fit_int_hc3 = sm.WLS(sub_int["log_hr_os"].to_numpy(dtype=float), X_int, weights=w_int).fit(cov_type="HC3")
    ol_sub = sub_int[sub_int["masking_bin"] == "Open-Label"].reset_index(drop=True)
    bl_sub = sub_int[sub_int["masking_bin"] == "Double/Multi-Blind"].reset_index(drop=True)
    def _wr2_fast(d_in):
        xv = d_in["log_hr_pfs"].to_numpy(dtype=float)
        yv = d_in["log_hr_os"].to_numpy(dtype=float)
        wv = 1.0 / (d_in["os_se"].to_numpy(dtype=float) ** 2)
        xm, ym = np.average(xv, weights=wv), np.average(yv, weights=wv)
        cov = np.average((xv - xm) * (yv - ym), weights=wv)
        return float((cov ** 2) / (np.average((xv - xm) ** 2, weights=wv) * np.average((yv - ym) ** 2, weights=wv)))
    obs_r2_diff = _wr2_fast(bl_sub) - _wr2_fast(ol_sub)
    int_rng = np.random.default_rng(SEED + 99)
    r2_diffs = np.array([
        _wr2_fast(bl_sub.iloc[int_rng.integers(0, len(bl_sub), len(bl_sub))])
        - _wr2_fast(ol_sub.iloc[int_rng.integers(0, len(ol_sub), len(ol_sub))])
        for _ in range(1000)
    ])
    r2_ci_lo, r2_ci_hi = np.percentile(r2_diffs, [2.5, 97.5])
    r2_p_boot = float(2.0 * min(np.mean(r2_diffs <= 0.0), np.mean(r2_diffs >= 0.0)))
    mod2["masking_by_surrogate_interaction"] = {
        "n": int(len(sub_int)),
        "open_label_slope": round(float(fit_int_std.params["log_hr_pfs"] + fit_int_std.params["inter"]), 4),
        "blinded_slope": round(float(fit_int_std.params["log_hr_pfs"]), 4),
        "delta_slope_ol_minus_bl": round(float(fit_int_std.params["inter"]), 4),
        "se_standard": round(float(fit_int_std.bse["inter"]), 4),
        "ci_lo_standard": round(float(fit_int_std.conf_int().loc["inter", 0]), 4),
        "ci_hi_standard": round(float(fit_int_std.conf_int().loc["inter", 1]), 4),
        "p_standard": float(fit_int_std.pvalues["inter"]),
        "se_hc3": round(float(fit_int_hc3.bse["inter"]), 4),
        "ci_lo_hc3": round(float(fit_int_hc3.conf_int().loc["inter", 0]), 4),
        "ci_hi_hc3": round(float(fit_int_hc3.conf_int().loc["inter", 1]), 4),
        "p_hc3": float(fit_int_hc3.pvalues["inter"]),
        "weighted_r2_diff_bl_minus_ol": round(float(obs_r2_diff), 4),
        "weighted_r2_diff_ci_lo": round(float(r2_ci_lo), 4),
        "weighted_r2_diff_ci_hi": round(float(r2_ci_hi), 4),
        "weighted_r2_diff_boot_p": r2_p_boot,
    }

    # Sensitivity excluding single parser-flagged mismatched pair (NCT03924869; manually confirmed ITT)
    df_p461 = df_paired[df_paired["pair_status"] != "mismatched"].copy()
    x461 = df_p461["log_hr_pfs"].to_numpy(dtype=float)
    y461 = df_p461["log_hr_os"].to_numpy(dtype=float)
    w461 = 1.0 / (df_p461["os_se"].to_numpy(dtype=float) ** 2)
    fit461 = sm.WLS(y461, sm.add_constant(x461), weights=w461).fit()
    mod2["excluding_nct03924869_sensitivity"] = {
        "n_paired_matched": int(len(df_p461)),
        "excluded_nct": "NCT03924869",
        "manual_audit_note": "Raw ClinicalTrials.gov JSON confirms both EFS (HR 0.92) and OS (HR 1.33) analyzed all randomized participants (ITT); regex flagged OS solely because statisticalComment began with 'Per protocol, since the EFS null hypothesis was not rejected...'",
        "weighted_r2": round(_wr2_fast(df_p461), 4),
        "slope_beta": round(float(fit461.params[1]), 4),
        "n_pfs_sig_pos": int(df_p461["pfs_sig_pos"].sum()),
        "n_pfs_sig_with_os_sig": int((df_p461["pfs_sig_pos"] & df_p461["os_sig_pos"]).sum()),
    }
    mod2["meta_regression_sensitivity"] = sens

    print("\n--- Module 2 Summary ---")
    print(f"  Paired HR trials={len(df_paired)} | Pos PFS={len(df_pos)} | OS confirmed={mod2['os_confirmation_rate_among_pos_pfs_pct']}%")
    print("  Pooled RHR (All):", mod2["pooled_rhr_all_paired"]["est"], "CI:", mod2["pooled_rhr_all_paired"]["ci_lo"], "-", mod2["pooled_rhr_all_paired"]["ci_hi"])
    print("  Pooled RHR (Pos PFS):", mod2["pooled_rhr_pos_pfs"]["est"], "CI:", mod2["pooled_rhr_pos_pfs"]["ci_lo"], "-", mod2["pooled_rhr_pos_pfs"]["ci_hi"])
    print("  Weighted R2 (All):", mod2["surrogate_regression_all"])
    print("  Pos RHR Open-Label vs Blinded:", mod2["pooled_rhr_pos_by_masking"]["Open-Label"]["est"], "vs", mod2["pooled_rhr_pos_by_masking"]["Double/Multi-Blind"]["est"])

    # --------------------------------------------------------------------------
    # MODULE 3A: GOLD-STANDARD TRUE-IPD RECONSTRUCTION & JACKSON/WHITE MI BENCHMARK
    # --------------------------------------------------------------------------
    print("\n--- Running Module 3A: Gold-Standard True-IPD Benchmarks (CheckMate 025 + IMmotion150 + Intergroup 0035) ---")
    # 1. CheckMate 025 (Phase III RCT: Nivolumab N=406 vs Everolimus N=397, PFS & OS)
    xl_cm = pd.ExcelFile(RAW_DIR / "validation/braun_2020_checkmate025_true_ipd.xlsx")
    cm = xl_cm.parse("S1_Clinical_and_Immune_Data", skiprows=1)
    if "Arm" not in cm.columns:
        cm = xl_cm.parse("S1_Clinical_and_Immune_Data")
    cm025 = cm[cm["Cohort"] == "CM-025"].copy()
    cm025["arm_exp"] = (cm025["Arm"] == "NIVOLUMAB").astype(int)

    # 2. IMmotion150 (Randomized Phase II: Atezo+Bev N=88 vs Sunitinib N=89; Atezo Mono N=86 vs Sunitinib N=89)
    imm = pd.read_csv(RAW_DIR / "validation/immotion150_true_ipd_merged.tsv", sep="\t")
    imm["pfs_event"] = imm["PFS_STATUS"].astype(str).str.startswith("1").astype(int)
    imm_ab_sun = imm[((imm["ICI_RX"] == "Atezolizumab") & (imm["NON_ICI_RX"] == "Bevacizumab")) | (imm["NON_ICI_RX"] == "Sunitinib")].copy()
    imm_ab_sun["arm_exp"] = (imm_ab_sun["ICI_RX"] == "Atezolizumab").astype(int)
    imm_a_sun = imm[((imm["ICI_RX"] == "Atezolizumab") & (imm["NON_ICI_RX"].isna())) | (imm["NON_ICI_RX"] == "Sunitinib")].copy()
    imm_a_sun["arm_exp"] = (imm_a_sun["ICI_RX"] == "Atezolizumab").astype(int)

    # 3. Intergroup 0035 Colon Phase III RCT (Lev+5FU N=304 vs Obs N=315; RFS [etype=1] & OS [etype=2]; time in days -> months)
    col = pd.read_csv(RAW_DIR / "validation/intergroup0035_colon_true_ipd.tsv", sep="\t")
    col["time_mo"] = col["time"] / 30.4375
    col_rfs = col[(col["etype"] == 1) & (col["rx"].isin(["Lev+5FU", "Obs"]))].copy()
    col_rfs["arm_exp"] = (col_rfs["rx"] == "Lev+5FU").astype(int)
    col_os = col[(col["etype"] == 2) & (col["rx"].isin(["Lev+5FU", "Obs"]))].copy()
    col_os["arm_exp"] = (col_os["rx"] == "Lev+5FU").astype(int)
    death_lu = col_os[["id", "time_mo", "status"]].drop_duplicates("id").rename(
        columns={"time_mo": "death_time", "status": "death_event"}
    )
    col_rfs = col_rfs.merge(death_lu, on="id", how="left")
    n_ipd_cm = int(len(cm025))
    n_ipd_imm = int(len(imm_ab_sun))
    n_ipd_col = int(col_os["id"].nunique())
    n_ipd_analyzed = int(n_ipd_cm + n_ipd_imm + n_ipd_col)

    ipd_specs = [
        ("CheckMate 025 (PFS)", "Nivolumab vs Everolimus (Open-Label Ph3)", cm025[["PFS", "PFS_CNSR", "arm_exp"]].rename(columns={"PFS": "time", "PFS_CNSR": "event"})),
        ("CheckMate 025 (OS)", "Nivolumab vs Everolimus (Open-Label Ph3)", cm025[["OS", "OS_CNSR", "arm_exp"]].rename(columns={"OS": "time", "OS_CNSR": "event"})),
        ("IMmotion150 (PFS: Atezo+Bev)", "Atezo+Bev vs Sunitinib (Open-Label Ph2)", imm_ab_sun[["PFS_MONTHS", "pfs_event", "arm_exp"]].rename(columns={"PFS_MONTHS": "time", "pfs_event": "event"})),
        ("Intergroup 0035 Colon (RFS)", "Levamisole+5-FU vs Obs (Open-Label Ph3)", col_rfs[["time_mo", "status", "arm_exp", "death_time", "death_event"]].rename(columns={"time_mo": "time", "status": "event"})),
        ("Intergroup 0035 Colon (OS)", "Levamisole+5-FU vs Obs (Open-Label Ph3)", col_os[["time_mo", "status", "arm_exp"]].rename(columns={"time_mo": "time", "status": "event"})),
    ]

    ipd_results = []
    ipd_bench_rows = []
    for name, desc, df_ep in ipd_specs:
        true_fit = fit_cox_two_arm(df_ep)
        rec_df = reconstruct_two_arm_benchmark(df_ep, n_grid=200)
        rec_fit = fit_cox_two_arm(rec_df)

        hr_rel_err = abs(rec_fit["hr"] - true_fit["hr"]) / true_fit["hr"] * 100.0
        med_err_exp = abs(rec_fit["med_exp"] - true_fit["med_exp"]) if (rec_fit["med_exp"] and true_fit["med_exp"]) else None
        med_err_ctrl = abs(rec_fit["med_ctrl"] - true_fit["med_ctrl"]) if (rec_fit["med_ctrl"] and true_fit["med_ctrl"]) else None
        drmst_abs_err = abs(rec_fit["drmst"] - true_fit["drmst"])

        # Run Jackson/White Delta-Adjusted MI on True-IPD (100%, 75%, 50% tight-cap gradients) AND Reconstructed-IPD (100% cap)
        mi_true_100 = jackson_white_tipping_point_ipd(df_ep, M=100, cap_frac=1.0, target_arm=1)
        mi_true_75 = jackson_white_tipping_point_ipd(df_ep, M=100, cap_frac=0.75, target_arm=1)
        mi_true_50 = jackson_white_tipping_point_ipd(df_ep, M=100, cap_frac=0.50, target_arm=1)
        mi_rec_100 = jackson_white_tipping_point_ipd(rec_df, M=100, cap_frac=1.0, target_arm=1)

        rec_obj = {
            "cohort_endpoint": name,
            "comparison": desc,
            "true_ipd": true_fit,
            "reconstructed_ipd": rec_fit,
            "hr_rel_err_pct": round(hr_rel_err, 2),
            "med_abs_err_exp_mo": round(med_err_exp, 3) if med_err_exp is not None else None,
            "med_abs_err_ctrl_mo": round(med_err_ctrl, 3) if med_err_ctrl is not None else None,
            "drmst_abs_err_mo": round(drmst_abs_err, 3),
            "mi_true_cap100": mi_true_100,
            "mi_true_cap75": mi_true_75,
            "mi_true_cap50": mi_true_50,
            "mi_rec_cap100": mi_rec_100,
        }
        ipd_results.append(rec_obj)
        ipd_bench_rows.append({
            "Cohort_Endpoint": name,
            "N_Exp": true_fit["n_exp"],
            "N_Ctrl": true_fit["n_ctrl"],
            "True_HR": round(true_fit["hr"], 3),
            "Rec_HR": round(rec_fit["hr"], 3),
            "HR_Rel_Err_Pct": round(hr_rel_err, 2),
            "True_dRMST_mo": round(true_fit["drmst"], 2),
            "Rec_dRMST_mo": round(rec_fit["drmst"], 2),
            "True_RevKM_HRcensor": round(true_fit["rev_km_hr_censor"], 3),
            "Rec_RevKM_HRcensor": round(rec_fit["rev_km_hr_censor"], 3),
            "Early_NonAdmin_Cens_Exp_Pct": round(true_fit["early_cens_exp_pct"], 1),
            "Early_NonAdmin_Cens_Ctrl_Pct": round(true_fit["early_cens_ctrl_pct"], 1),
            "MI_True_HR_lam1p5": round(mi_true_100["grid"][2]["hr"], 3),
            "MI_True_HR_lam2p0": round(mi_true_100["grid"][4]["hr"], 3),
            "MI_True_HR_lam3p0": round(mi_true_100["grid"][6]["hr"], 3),
            "MI_Rec_HR_lam2p0": round(mi_rec_100["grid"][4]["hr"], 3),
            "Lambda_Star_Cap100": mi_true_100["lambda_star"] if mi_true_100["lambda_star"] else (">3.0" if mi_true_100["robust_gt3"] else "NS_Base"),
            "Lambda_Star_Cap50": mi_true_50["lambda_star"] if mi_true_50["lambda_star"] else (">3.0" if mi_true_50["robust_gt3"] else "NS_Base"),
        })
        print(f"  {name:30s} | True HR={true_fit['hr']:.3f} vs Rec={rec_fit['hr']:.3f} (err {hr_rel_err:.2f}%) | RevKM HRc={true_fit['rev_km_hr_censor']:.3f} | dRMST={true_fit['drmst']:.2f} vs {rec_fit['drmst']:.2f} | MI(lam=2)={mi_true_100['grid'][4]['hr']:.3f} vs Rec={mi_rec_100['grid'][4]['hr']:.3f}")

    # Cross-benchmark ICC metrics (True-IPD vs Guyot Reconstructed-IPD)
    icc_hr = compute_icc_2_1([r["true_ipd"]["hr"] for r in ipd_results], [r["reconstructed_ipd"]["hr"] for r in ipd_results])
    icc_drmst = compute_icc_2_1([r["true_ipd"]["drmst"] for r in ipd_results], [r["reconstructed_ipd"]["drmst"] for r in ipd_results])
    icc_mi_lam2 = compute_icc_2_1([r["mi_true_cap100"]["grid"][4]["hr"] for r in ipd_results], [r["mi_rec_cap100"]["grid"][4]["hr"] for r in ipd_results])
    max_hr_err = max(r["hr_rel_err_pct"] for r in ipd_results)
    mean_hr_err = float(np.mean([r["hr_rel_err_pct"] for r in ipd_results]))
    pd.DataFrame(ipd_bench_rows).to_csv(TAB_DIR / "TableS5_TrueIPD_Reconstruction_and_MI_Sensitivity.csv", index=False)

    # --------------------------------------------------------------------------
    # MODULE 3B: PAN-CANCER TRIAL-LEVEL ANALYTIC TIPPING-POINT (lambda*) ENGINE
    # --------------------------------------------------------------------------
    print("\n--- Running Module 3B: Trial-Level Tipping-Point (lambda*) Fragility Engine ---")
    # Evaluate ALL statistically significant positive PFS/EFS/DFS randomized Phase III trials (N = all pfs_sig_pos across df_rand)
    df_pfs_pos_all = df_rand[(df_rand["has_pfs_hr"]) & (df_rand["pfs_hr"] < 1.0) & (df_rand["pfs_ci_hi"] < 1.0)].copy()

    # Primary f is the experimental-arm excess, capped by the experimental-arm discontinuation rate.
    # Unsigned |Exp-Ctrl| is not identifiable as experimental-arm informative censoring: it assigns
    # control-arm withdrawal to the experimental arm and can exceed that arm's observed dropout.
    df_tp_flow = df_pfs_pos_all[df_pfs_pos_all["abs_delta_nonadmin_pp"].notna()].copy()
    df_tp_flow["f_identified_pp"] = np.minimum(
        np.maximum(df_tp_flow["delta_nonadmin_pp"].to_numpy(dtype=float), 0.0),
        df_tp_flow["nonadmin_exp_pct"].to_numpy(dtype=float),
    )
    n_f_exceeds_exp = int((df_tp_flow["abs_delta_nonadmin_pp"] > df_tp_flow["nonadmin_exp_pct"] + 1e-6).sum())
    n_zero_exp = int((df_tp_flow["nonadmin_exp_pct"] <= 1e-8).sum())

    def run_tp_suite(df_sub, excess_col, cap_frac, inflate_variance=False):
        recs = []
        for idx, row in df_sub.iterrows():
            tp = analytic_tipping_point_trial(
                row["pfs_hr"], row["pfs_se"], row[excess_col],
                cap_frac=cap_frac, inflate_variance=inflate_variance,
            )
            if tp is not None:
                tp["nctId"] = row["nctId"]
                tp["masking_bin"] = row["masking_bin"]
                tp["modality"] = row["modality"]
                tp["has_os_sig"] = bool(row["has_os_hr"] and row["os_hr"] < 1.0 and row["os_ci_hi"] < 1.0)
                tp["has_os_hr"] = bool(row["has_os_hr"])
                tp["pfs_hr"] = float(row["pfs_hr"])
                tp["excess_pp"] = float(row[excess_col])
                tp["nonadmin_exp_pct"] = float(row["nonadmin_exp_pct"])
                recs.append(tp)
        return pd.DataFrame(recs)

    tp_id_100 = run_tp_suite(df_tp_flow, "f_identified_pp", 1.0, inflate_variance=False)
    tp_id_75 = run_tp_suite(df_tp_flow, "f_identified_pp", 0.75, inflate_variance=False)
    tp_id_50 = run_tp_suite(df_tp_flow, "f_identified_pp", 0.50, inflate_variance=False)
    tp_unsigned_100 = run_tp_suite(df_tp_flow, "abs_delta_nonadmin_pp", 1.0, inflate_variance=True)
    tp_id_inflated = run_tp_suite(df_tp_flow, "f_identified_pp", 1.0, inflate_variance=True)
    zero_ids = set(df_tp_flow.loc[df_tp_flow["nonadmin_exp_pct"] <= 1e-8, "nctId"])
    unsigned_flip_ids = set(tp_unsigned_100.loc[tp_unsigned_100["flipped_lam_2p5"], "nctId"])
    n_zero_exp_flipped_unsigned = int(len(zero_ids & unsigned_flip_ids))
    # Downstream summaries use the identified analysis as the primary.
    tp_abs_100, tp_abs_75, tp_abs_50 = tp_id_100, tp_id_75, tp_id_50
    tp_exp_only = tp_id_inflated

    def summarize_tp(tdf):
        if len(tdf) == 0:
            return None
        ls = tdf["lambda_star"].dropna()
        return {
            "n_trials": int(len(tdf)),
            "flip_lam1p5_n": int(tdf["flipped_lam_1p5"].sum()),
            "flip_lam1p5_pct": round(float(tdf["flipped_lam_1p5"].mean() * 100.0), 1),
            "flip_lam2p0_n": int(tdf["flipped_lam_2p0"].sum()),
            "flip_lam2p0_pct": round(float(tdf["flipped_lam_2p0"].mean() * 100.0), 1),
            "flip_lam2p5_n": int(tdf["flipped_lam_2p5"].sum()),
            "flip_lam2p5_pct": round(float(tdf["flipped_lam_2p5"].mean() * 100.0), 1),
            "flip_lam3p0_n": int(tdf["flipped_lam_3p0"].sum()),
            "flip_lam3p0_pct": round(float(tdf["flipped_lam_3p0"].mean() * 100.0), 1),
            "robust_gt3_pct": round(float(tdf["robust_gt3"].mean() * 100.0), 1),
            "median_lambda_star_among_flippable": round(float(ls.median()), 2) if len(ls) else None,
        }

    # Merge primary tp_abs_100 (and 75/50) back onto df_paired for downstream plotting
    tp_map = tp_abs_100.set_index("nctId")[["lambda_star", "flipped_lam_1p5", "flipped_lam_2p0", "flipped_lam_2p5", "flipped_lam_3p0", "robust_gt3"]].to_dict("index")
    df_paired["tp_lambda_star"] = df_paired["nctId"].map(lambda x: tp_map.get(x, {}).get("lambda_star"))
    df_paired["tp_flip_2p0"] = df_paired["nctId"].map(lambda x: tp_map.get(x, {}).get("flipped_lam_2p0"))
    df_paired["tp_flip_2p5"] = df_paired["nctId"].map(lambda x: tp_map.get(x, {}).get("flipped_lam_2p5"))

    # Fisher test: Open-Label vs Blinded fragility at lambda = 2.0 and 2.5
    tp_ol = tp_abs_100[tp_abs_100["masking_bin"] == "Open-Label"]
    tp_bl = tp_abs_100[tp_abs_100["masking_bin"] == "Double/Multi-Blind"]
    ct_tp2 = [[int(tp_ol["flipped_lam_2p0"].sum()), int((~tp_ol["flipped_lam_2p0"]).sum())],
              [int(tp_bl["flipped_lam_2p0"].sum()), int((~tp_bl["flipped_lam_2p0"]).sum())]]
    or_tp2, p_tp2 = stats.fisher_exact(ct_tp2)
    ct_tp25 = [[int(tp_ol["flipped_lam_2p5"].sum()), int((~tp_ol["flipped_lam_2p5"]).sum())],
               [int(tp_bl["flipped_lam_2p5"].sum()), int((~tp_bl["flipped_lam_2p5"]).sum())]]
    or_tp25, p_tp25 = stats.fisher_exact(ct_tp25)

    # Fragile (flipped at lam<=2.5) vs Robust (lam*>2.5) OS confirmation rate!
    tp_with_os = tp_abs_100[tp_abs_100["has_os_hr"]]
    frag_os = tp_with_os[tp_with_os["flipped_lam_2p5"]]
    rob_os = tp_with_os[~tp_with_os["flipped_lam_2p5"]]
    ct_os_frag = [[int(frag_os["has_os_sig"].sum()), int((~frag_os["has_os_sig"]).sum())],
                  [int(rob_os["has_os_sig"].sum()), int((~rob_os["has_os_sig"]).sum())]]
    or_os_frag, p_os_frag = stats.fisher_exact(ct_os_frag)

    mod3 = {
        "true_ipd_benchmarks": {
            "n_rcts": 3,
            "n_endpoints": len(ipd_results),
            "total_true_ipd_patients_benchmarked": n_ipd_analyzed,
            "patients_checkmate025": n_ipd_cm,
            "patients_immotion150_atezo_bev_vs_sunitinib": n_ipd_imm,
            "patients_intergroup0035_lev5fu_vs_observation": n_ipd_col,
            "denominator_note": "Unique patients in the fitted contrasts. Atezolizumab monotherapy and levamisole monotherapy were not analyzed and are not counted. PFS and OS on the same patients are not double-counted.",
            "icc_hr_true_vs_reconstructed": round(icc_hr, 4),
            "icc_drmst_true_vs_reconstructed": round(icc_drmst, 4),
            "icc_mi_lam2_true_vs_reconstructed": round(icc_mi_lam2, 4),
            "max_hr_rel_err_pct": round(max_hr_err, 2),
            "mean_hr_rel_err_pct": round(mean_hr_err, 2),
            "endpoints": ipd_results,
        },
        "trial_level_tipping_point": {
            "total_pfs_sig_pos_trials": int(len(df_pfs_pos_all)),
            "evaluated_with_flow_n": int(len(tp_abs_100)),
            "primary_definition": "experimental_arm_excess_capped_by_experimental_discontinuation_fixed_lambda_no_variance_inflation",
            "primary_cap100_abs": summarize_tp(tp_abs_100),
            "sensitivity_cap75_abs": summarize_tp(tp_abs_75),
            "sensitivity_cap50_abs": summarize_tp(tp_abs_50),
            "sensitivity_exp_excess_only_cap100": summarize_tp(tp_exp_only),
            "sensitivity_unsigned_abs_variance_inflated": summarize_tp(tp_unsigned_100),
            "unsigned_fraction_exceeds_experimental_dropout_n": n_f_exceeds_exp,
            "zero_experimental_dropout_n": n_zero_exp,
            "zero_experimental_dropout_flipped_by_unsigned_lam2p5_n": n_zero_exp_flipped_unsigned,
            "by_masking_cap100": {
                k: summarize_tp(tp_abs_100[tp_abs_100["masking_bin"] == k])
                for k in ("Open-Label", "Double/Multi-Blind")
            },
            "by_modality_cap100": {
                k: summarize_tp(tp_abs_100[tp_abs_100["modality"] == k])
                for k in ("ADC", "ICI", "Targeted/TKI", "Cytotoxic/Endocrine/Other")
                if len(tp_abs_100[tp_abs_100["modality"] == k]) >= 3
            },
            "masking_fisher_lam2p0": {"or": round(float(or_tp2), 2), "p": float(p_tp2)},
            "masking_fisher_lam2p5": {"or": round(float(or_tp25), 2), "p": float(p_tp25)},
            "os_confirmation_fragile_vs_robust_lam2p5": {
                "fragile_n": int(len(frag_os)),
                "fragile_os_confirmed_pct": round(float(frag_os["has_os_sig"].mean() * 100.0), 1) if len(frag_os) else None,
                "robust_n": int(len(rob_os)),
                "robust_os_confirmed_pct": round(float(rob_os["has_os_sig"].mean() * 100.0), 1) if len(rob_os) else None,
                "fisher_or": round(float(or_os_frag), 2),
                "fisher_p": float(p_os_frag),
            },
        },
    }

    # Save Cap Gradient Sensitivity Table S6
    s6_rows = []
    for cap_lbl, tdf in [
        ("Primary: experimental-arm excess, 100% cap, fixed lambda", tp_abs_100),
        ("Primary gradient: experimental-arm excess, 75% cap", tp_abs_75),
        ("Primary gradient: experimental-arm excess, 50% cap", tp_abs_50),
        ("Sensitivity: experimental-arm excess with variance inflation", tp_exp_only),
        ("Sensitivity: unsigned absolute imbalance with variance inflation", tp_unsigned_100),
    ]:
        s = summarize_tp(tdf)
        s6_rows.append({"Scenario": cap_lbl, **s})
    pd.DataFrame(s6_rows).to_csv(TAB_DIR / "TableS6_TippingPoint_CapGradient_Sensitivity.csv", index=False)

    print("  Trial-level TP (cap 100%):", mod3["trial_level_tipping_point"]["primary_cap100_abs"])
    print("  Trial-level TP (cap 50%):", mod3["trial_level_tipping_point"]["sensitivity_cap50_abs"])
    print("  Open-Label vs Blinded TP(2.5):", mod3["trial_level_tipping_point"]["by_masking_cap100"]["Open-Label"]["flip_lam2p5_pct"], "% vs",
          mod3["trial_level_tipping_point"]["by_masking_cap100"]["Double/Multi-Blind"]["flip_lam2p5_pct"], "% (p=", p_tp25, ")")
    print("  OS confirmation (Fragile vs Robust):", mod3["trial_level_tipping_point"]["os_confirmation_fragile_vs_robust_lam2p5"])

    # --------------------------------------------------------------------------
    # MODULE 4: TRANSATLANTIC US FDA vs EU EMA DIVERGENCE & ESMO-MCBS v2.0 AUDIT
    # --------------------------------------------------------------------------
    print("\n--- Running Module 4: US FDA vs EU EMA Regulatory Divergence & ESMO-MCBS v2.0 Audit ---")
    ct_lookup = df_all.set_index("nctId").to_dict("index")

    esmo_rows = []
    for rec in esmo_raw:
        nct = str(rec.get("nct") or "").strip().upper()
        phase = str(rec.get("phase") or "")
        is_ph3 = ("III" in phase or "3" in phase)
        ev_out = str(rec.get("evaluatedOutcome") or "")
        if "OS" in ev_out and not re.search(r"PFS|DFS|EFS|RFS|MFS", ev_out):
            ep_cat = "OS"
        elif re.search(r"PFS|DFS|EFS|RFS|MFS|rPFS|iDFS", ev_out):
            ep_cat = "PFS/EFS/DFS"
        elif re.search(r"ORR|RR|pCR", ev_out):
            ep_cat = "ORR/pCR"
        else:
            ep_cat = "Other"

        nc_score = rec.get("finalNonCurativeScoreV2")
        cur_score = rec.get("finalCurativeScoreV2")
        is_curative = cur_score in ("A", "B", "C")
        substantial = (str(nc_score) in ("4", "5")) or (str(cur_score) == "A")

        fda_status, fda_dt = parse_regulatory_status_and_date(rec.get("fdaApproval"))
        ema_status, ema_dt = parse_regulatory_status_and_date(rec.get("emaApproval"))
        has_fda = fda_status in ("approved", "approved_nodate")
        has_ema = ema_status in ("approved", "approved_nodate")
        ema_pending = ema_status == "pending"
        lag_days = int((ema_dt - fda_dt).days) if (has_fda and has_ema and fda_dt is not None and ema_dt is not None) else np.nan

        pfs_h, pfs_lo, pfs_hi = parse_esmo_hr(rec.get("pfsHr") or rec.get("dfsHr") or rec.get("efsHr") or rec.get("rfsHr"))
        os_h, os_lo, os_hi = parse_esmo_hr(rec.get("osHr"))

        ct_info = ct_lookup.get(nct, {})
        tc_raw = str(rec.get("therapeuticClass") or "")
        if "antibody-drug" in tc_raw.lower():
            e_mod = "ADC"
        elif "immuno" in tc_raw.lower():
            e_mod = "ICI"
        elif "kinase" in tc_raw.lower() or "targeted" in tc_raw.lower():
            e_mod = "Targeted/TKI"
        else:
            e_mod = "Cytotoxic/Endocrine/Other"

        # Sensitivity screen only. The historical "downgrade" flags indicate a shifted
        # point HR > 0.65 or an upper 95% confidence limit >= 1, not formal regrading.
        # Missing arm-level flow uses the median nonnegative experimental excess.
        downgrade_1p5 = downgrade_2p0 = downgrade_2p5 = False
        eval_mcbs_dg = (ep_cat == "PFS/EFS/DFS" and (not is_curative) and str(nc_score) in ("4", "5") and pfs_h is not None and pfs_lo is not None and pfs_hi is not None)
        if eval_mcbs_dg:
            dlt = ct_info.get("delta_nonadmin_pp")
            exp_pct = ct_info.get("nonadmin_exp_pct")
            if dlt is not None and exp_pct is not None and np.isfinite(dlt) and np.isfinite(exp_pct):
                f_pp = float(min(max(dlt, 0.0), exp_pct))
            else:
                ident = np.minimum(
                    np.maximum(df_dual["delta_nonadmin_pp"].to_numpy(dtype=float), 0.0),
                    df_dual["nonadmin_exp_pct"].to_numpy(dtype=float),
                )
                f_pp = float(np.nanmedian(ident))
            se_e = (math.log(pfs_hi) - math.log(pfs_lo)) / (2.0 * 1.959964)
            tp_e = analytic_tipping_point_trial(pfs_h, se_e, f_pp, cap_frac=1.0, inflate_variance=False)
            if tp_e:
                downgrade_1p5 = bool(tp_e["flipped_lam_1p5"] or tp_e["hr_lam_1p5"] > 0.65)
                downgrade_2p0 = bool(tp_e["flipped_lam_2p0"] or tp_e["hr_lam_2p0"] > 0.65)
                downgrade_2p5 = bool(tp_e["flipped_lam_2p5"] or tp_e["hr_lam_2p5"] > 0.65)

        esmo_rows.append({
            "scorecardId": rec.get("scorecardId"),
            "nctId": nct,
            "trialName": rec.get("trialName"),
            "testedAgent": rec.get("testedAgent"),
            "phase": phase,
            "is_phase3": is_ph3,
            "modality": e_mod,
            "tumourType": rec.get("tumourType"),
            "evaluatedOutcome": ev_out,
            "endpoint_cat": ep_cat,
            "is_curative": is_curative,
            "noncurative_score": str(nc_score) if nc_score is not None else "",
            "curative_score": str(cur_score) if cur_score is not None else "",
            "substantial_benefit": substantial,
            "has_fda": has_fda,
            "has_ema": has_ema,
            "ema_pending": ema_pending,
            "fda_date": str(fda_dt.date()) if fda_dt is not None else "",
            "ema_date": str(ema_dt.date()) if ema_dt is not None else "",
            "ema_minus_fda_days": lag_days,
            "pfs_hr_esmo": pfs_h,
            "os_hr_esmo": os_h,
            "in_ctgov_phase3": nct in ct_lookup,
            "ctgov_masking": ct_info.get("masking_bin", ""),
            "ctgov_abs_delta_na": ct_info.get("abs_delta_nonadmin_pp", np.nan),
            "eval_mcbs_downgrade": eval_mcbs_dg,
            "mcbs_downgrade_lam1p5": downgrade_1p5,
            "mcbs_downgrade_lam2p0": downgrade_2p0,
            "mcbs_downgrade_lam2p5": downgrade_2p5,
        })

    df_esmo = pd.DataFrame(esmo_rows)
    df_esmo_ph3 = df_esmo[df_esmo["is_phase3"]].copy()
    df_esmo.to_csv(RES_DIR / "esmo_fda_ema_regulatory_table.csv", index=False)

    # EMA EPAR Official Human Oncology Universe Audit (N = 629)
    ema_onc = ema_oncology_records(ema_raw)
    ema_status_counts = Counter(r.get("medicine_status") for r in ema_onc)
    write_ema_dispositions(ema_onc)

    # Cross-link EMA Refused & Application Withdrawn oncology medicines against US openFDA Drugs@FDA approvals!
    fda_active_map = defaultdict(list)
    for app in fda_raw:
        app_no = app.get("application_number", "")
        subs = app.get("submissions", [])
        orig_ap_dates = [s.get("submission_status_date") for s in subs if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP" and s.get("submission_status_date")]
        priority_flags = [s.get("review_priority") for s in subs if s.get("submission_type") == "ORIG" and s.get("review_priority")]
        earliest_dt = min(orig_ap_dates) if orig_ap_dates else None
        for p in app.get("products", []):
            for ing in p.get("active_ingredients", []):
                nm = str(ing.get("name", "")).strip().lower()
                if nm:
                    tok = nm.split()[0]
                    fda_active_map[nm].append({"app": app_no, "date": earliest_dt, "priority": priority_flags[0] if priority_flags else ""})
                    if len(tok) >= 5:
                        fda_active_map[tok].append({"app": app_no, "date": earliest_dt, "priority": priority_flags[0] if priority_flags else ""})

    ema_neg_rows = []
    ema_auth_lag_days = []
    for r in ema_onc:
        sub_raw = str(r.get("active_substance") or r.get("international_non_proprietary_name_common_name") or "").lower().strip()
        tok0 = re.split(r"[,;/\s]+", sub_raw)[0] if sub_raw else ""
        fda_hits = fda_active_map.get(sub_raw) or (fda_active_map.get(tok0) if len(tok0) >= 5 else None)
        fda_dates = sorted([h["date"] for h in (fda_hits or []) if h.get("date") and len(h["date"]) == 8])
        fda_earliest = pd.to_datetime(fda_dates[0], format="%Y%m%d", errors="coerce") if fda_dates else pd.NaT

        st = r.get("medicine_status")
        if st in ("Refused", "Application withdrawn"):
            ema_neg_rows.append({
                "EMA_Medicine": r.get("name_of_medicine"),
                "Active_Substance": r.get("active_substance"),
                "EMA_Status": st,
                "Decision_Date": r.get("refusal_of_marketing_authorisation_date") or r.get("withdrawal_of_application_date") or "",
                "FDA_Approved_Match": bool(fda_dates),
                "FDA_Earliest_Orig_Approval": str(fda_earliest.date()) if pd.notna(fda_earliest) else "",
                "ATC": r.get("atc_code_human") or "",
            })
        elif st == "Authorised" and pd.notna(fda_earliest):
            ema_ma = pd.to_datetime(r.get("marketing_authorisation_date"), dayfirst=True, errors="coerce")
            if pd.notna(ema_ma) and ema_ma.year >= 2015 and fda_earliest.year >= 2014:
                diff_d = int((ema_ma - fda_earliest).days)
                if -730 <= diff_d <= 2500:
                    ema_auth_lag_days.append({
                        "medicine": r.get("name_of_medicine"),
                        "substance": sub_raw,
                        "ema_date": str(ema_ma.date()),
                        "fda_date": str(fda_earliest.date()),
                        "lag_days": diff_d,
                        "conditional": r.get("conditional_approval") == "Yes",
                    })

    df_ema_neg = pd.DataFrame(ema_neg_rows)
    df_ema_neg.to_csv(TAB_DIR / "TableS8_EMA_Refused_Withdrawn_Oncology_Audit.csv", index=False)
    df_ema_neg.to_csv(RES_DIR / "TableS8_EMA_Refused_Withdrawn_Oncology_Audit.csv", index=False)
    df_ema_lag = pd.DataFrame(ema_auth_lag_days)

    # Summarize Module 4 (strictly distinguishing finalized approvals from pending EC decisions and non-approvals)
    ph3_both = df_esmo_ph3[df_esmo_ph3["has_fda"] & df_esmo_ph3["has_ema"]]
    ph3_fda_ema_pending = df_esmo_ph3[df_esmo_ph3["has_fda"] & (~df_esmo_ph3["has_ema"]) & df_esmo_ph3["ema_pending"]]
    ph3_fda_only = df_esmo_ph3[df_esmo_ph3["has_fda"] & (~df_esmo_ph3["has_ema"]) & (~df_esmo_ph3["ema_pending"])]
    ph3_ema_only = df_esmo_ph3[(~df_esmo_ph3["has_fda"]) & df_esmo_ph3["has_ema"]]
    ph3_lags = ph3_both["ema_minus_fda_days"].dropna()

    # Substantial clinical benefit (ESMO-MCBS v2.0 Grade 4-5 or A) by endpoint
    scb_by_ep = {}
    for ep in ("OS", "PFS/EFS/DFS", "ORR/pCR"):
        sub = df_esmo_ph3[df_esmo_ph3["endpoint_cat"] == ep]
        sub_all = df_esmo[df_esmo["endpoint_cat"] == ep]
        l_sub = sub["ema_minus_fda_days"].dropna()
        fda_only_mask = sub["has_fda"] & (~sub["has_ema"]) & (~sub["ema_pending"])
        fda_only_all_mask = sub_all["has_fda"] & (~sub_all["has_ema"]) & (~sub_all["ema_pending"])
        scb_by_ep[ep] = {
            "n_ph3": int(len(sub)),
            "substantial_ph3_n": int(sub["substantial_benefit"].sum()),
            "substantial_ph3_pct": round(float(sub["substantial_benefit"].mean() * 100.0), 1) if len(sub) else None,
            "n_all_phases": int(len(sub_all)),
            "substantial_all_pct": round(float(sub_all["substantial_benefit"].mean() * 100.0), 1) if len(sub_all) else None,
            "fda_only_ph3_n": int(fda_only_mask.sum()),
            "fda_only_ph3_pct": round(float(fda_only_mask.mean() * 100.0), 1) if len(sub) else None,
            "fda_only_all_n": int(fda_only_all_mask.sum()),
            "fda_only_all_pct": round(float(fda_only_all_mask.mean() * 100.0), 1) if len(sub_all) else None,
            "median_lag_days": round(float(l_sub.median()), 1) if len(l_sub) else None,
            "lag_iqr_lo": round(float(l_sub.quantile(0.25)), 1) if len(l_sub) else None,
            "lag_iqr_hi": round(float(l_sub.quantile(0.75)), 1) if len(l_sub) else None,
        }

    # Fisher test: Substantial benefit rate OS vs PFS/EFS/DFS in Phase III ESMO-MCBS v2.0
    sub_os_e = df_esmo_ph3[df_esmo_ph3["endpoint_cat"] == "OS"]
    sub_pfs_e = df_esmo_ph3[df_esmo_ph3["endpoint_cat"] == "PFS/EFS/DFS"]
    ct_scb = [[int(sub_os_e["substantial_benefit"].sum()), int((~sub_os_e["substantial_benefit"]).sum())],
              [int(sub_pfs_e["substantial_benefit"].sum()), int((~sub_pfs_e["substantial_benefit"]).sum())]]
    or_scb, p_scb = stats.fisher_exact(ct_scb)
    pfs_fo_n = int((sub_pfs_e["has_fda"] & (~sub_pfs_e["has_ema"]) & (~sub_pfs_e["ema_pending"])).sum())
    os_fo_n = int((sub_os_e["has_fda"] & (~sub_os_e["has_ema"]) & (~sub_os_e["ema_pending"])).sum())
    ct_fo = [[pfs_fo_n, int(len(sub_pfs_e) - pfs_fo_n)],
             [os_fo_n, int(len(sub_os_e) - os_fo_n)]]
    or_fo, p_fo = stats.fisher_exact(ct_fo)

    # ESMO-MCBS Grade 4-5 PFS downgrade summary
    dg_sub = df_esmo[df_esmo["eval_mcbs_downgrade"]]
    mod4 = {
        "esmo_mcbs_v2_universe": {
            "total_scorecards": int(len(df_esmo)),
            "phase3_scorecards": int(len(df_esmo_ph3)),
            "exact_nct_linked_to_ctgov": int(df_esmo["in_ctgov_phase3"].sum()),
            "ph3_both_fda_ema_n": int(len(ph3_both)),
            "ph3_fda_only_n": int(len(ph3_fda_only)),
            "ph3_fda_approved_ema_pending_n": int(len(ph3_fda_ema_pending)),
            "ph3_ema_only_n": int(len(ph3_ema_only)),
            "ph3_fda_only_pct_of_fda": round(float(len(ph3_fda_only) / max(len(ph3_both) + len(ph3_fda_only), 1) * 100.0), 1),
            "ph3_dated_lag_n": int(len(ph3_lags)),
            "ph3_pending_ema_excluded_n": int(df_esmo_ph3["ema_pending"].sum()),
            "ph3_median_ema_lag_days": round(float(ph3_lags.median()), 1) if len(ph3_lags) else None,
            "ph3_median_ema_lag_months": round(float(ph3_lags.median() / 30.4375), 1) if len(ph3_lags) else None,
            "ph3_lag_iqr_days": [round(float(ph3_lags.quantile(0.25)), 1), round(float(ph3_lags.quantile(0.75)), 1)] if len(ph3_lags) else None,
            "ph3_ema_slower_pct": round(float((ph3_lags > 0).mean() * 100.0), 1) if len(ph3_lags) else None,
            "by_endpoint": scb_by_ep,
            "substantial_benefit_os_vs_pfs_fisher": {"or": round(float(or_scb), 2), "p": float(p_scb)},
            "fda_only_pfs_vs_os_fisher": {"or": round(float(or_fo), 2), "p": float(p_fo)},
            "by_modality_ph3": {
                m: {
                    "n": int(len(g)),
                    "substantial_pct": round(float(g["substantial_benefit"].mean() * 100.0), 1),
                    "pfs_based_pct": round(float((g["endpoint_cat"] == "PFS/EFS/DFS").mean() * 100.0), 1),
                    "fda_only_pct": round(float((g["has_fda"] & (~g["has_ema"]) & (~g["ema_pending"])).mean() * 100.0), 1),
                    "median_lag_days": round(float(g["ema_minus_fda_days"].dropna().median()), 1) if g["ema_minus_fda_days"].notna().any() else None,
                }
                for m, g in df_esmo_ph3.groupby("modality")
            },
            "esmo_mcbs_pfs_grade45_downgrade": {
                "n_evaluable_pfs_grade45": int(len(dg_sub)),
                "downgrade_lam1p5_n": int(dg_sub["mcbs_downgrade_lam1p5"].sum()),
                "downgrade_lam1p5_pct": round(float(dg_sub["mcbs_downgrade_lam1p5"].mean() * 100.0), 1) if len(dg_sub) else None,
                "downgrade_lam2p0_n": int(dg_sub["mcbs_downgrade_lam2p0"].sum()),
                "downgrade_lam2p0_pct": round(float(dg_sub["mcbs_downgrade_lam2p0"].mean() * 100.0), 1) if len(dg_sub) else None,
                "downgrade_lam2p5_n": int(dg_sub["mcbs_downgrade_lam2p5"].sum()),
                "downgrade_lam2p5_pct": round(float(dg_sub["mcbs_downgrade_lam2p5"].mean() * 100.0), 1) if len(dg_sub) else None,
            },
        },
        "ema_epar_oncology_universe": {
            "total_ema_epar_records": int(len(ema_raw)),
            "human_oncology_records": int(len(ema_onc)),
            "authorised": int(ema_status_counts.get("Authorised", 0)),
            "withdrawn_post_auth": int(ema_status_counts.get("Withdrawn", 0)),
            "application_withdrawn": int(ema_status_counts.get("Application withdrawn", 0)),
            "refused": int(ema_status_counts.get("Refused", 0)),
            "conditional_approval_n": int(sum(1 for r in ema_onc if r.get("conditional_approval") == "Yes")),
            "accelerated_assessment_n": int(sum(1 for r in ema_onc if r.get("accelerated_assessment") == "Yes")),
            "refused_or_withdrawn_app_total": int(len(df_ema_neg)),
            "refused_or_withdrawn_with_fda_approval_n": int(df_ema_neg["FDA_Approved_Match"].sum()) if len(df_ema_neg) else 0,
            "refused_or_withdrawn_with_fda_approval_pct": round(float(df_ema_neg["FDA_Approved_Match"].mean() * 100.0), 1) if len(df_ema_neg) else None,
            "substance_level_matched_2015plus_n": int(len(df_ema_lag)),
            "substance_level_median_ema_lag_days": round(float(df_ema_lag["lag_days"].median()), 1) if len(df_ema_lag) else None,
            "substance_level_lag_iqr_days": [round(float(df_ema_lag["lag_days"].quantile(0.25)), 1), round(float(df_ema_lag["lag_days"].quantile(0.75)), 1)] if len(df_ema_lag) else None,
        },
        "openfda_oncology_apps": int(len(fda_raw)),
    }

    print("  ESMO-MCBS Phase III:", mod4["esmo_mcbs_v2_universe"]["phase3_scorecards"],
          "| Median EMA lag:", mod4["esmo_mcbs_v2_universe"]["ph3_median_ema_lag_days"], "days",
          "| SCB OS vs PFS:", scb_by_ep["OS"]["substantial_ph3_pct"], "% vs", scb_by_ep["PFS/EFS/DFS"]["substantial_ph3_pct"], "% (p=", p_scb, ")")
    print("  ESMO-MCBS PFS Grade 4-5 Downgrades:", mod4["esmo_mcbs_v2_universe"]["esmo_mcbs_pfs_grade45_downgrade"])
    print("  EMA EPAR Oncology:", mod4["ema_epar_oncology_universe"])

    # --------------------------------------------------------------------------
    # SAVE FROZEN MASTER RESULTS JSON & PUBLICATION TABLES
    # --------------------------------------------------------------------------
    df_rand.to_csv(RES_DIR / "ctgov_randomized_trials_analytic.csv", index=False)
    df_paired.to_csv(RES_DIR / "paired_hr_trials.csv", index=False)
    pd.DataFrame(ipd_bench_rows).to_csv(RES_DIR / "true_ipd_benchmark_results.csv", index=False)
    tp_abs_100.to_csv(RES_DIR / "tipping_point_trials_cap100.csv", index=False)

    master = {
        "study_id": "Study",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rng_seed": SEED,
        "module1_censoring_dropout": mod1,
        "module2_surrogate_attenuation": mod2,
        "module3_ipd_and_tipping_point": mod3,
        "module4_regulatory_fda_ema_esmo": mod4,
    }
    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean publication Table 1, Table 2, Table 3 CSVs
    t1_rows = []
    for grp_lbl, d in [
        ("Overall Dual-Endpoint Cohort", mod1["dual_overall"]),
        ("Masking: Open-Label", mod1["dual_by_masking"].get("Open-Label", {})),
        ("Masking: Double/Multi-Blind", mod1["dual_by_masking"].get("Double/Multi-Blind", {})),
        ("Masking: Single-Blind", mod1["dual_by_masking"]["Single-Blind"]),
        ("Modality: ICI", mod1["dual_by_modality"].get("ICI", {})),
        ("Modality: Targeted/TKI", mod1["dual_by_modality"].get("Targeted/TKI", {})),
        ("Modality: ADC", mod1["dual_by_modality"].get("ADC", {})),
        ("Modality: Bispecific/CAR-T", mod1["dual_by_modality"].get("Bispecific/CAR-T", {})),
        ("Modality: Cytotoxic/Endocrine/Other", mod1["dual_by_modality"].get("Cytotoxic/Endocrine/Other", {})),
    ]:
        t1_rows.append({
            "Stratum": grp_lbl,
            "Trials_N": d.get("n_trials"),
            "Enrolled_Patients": d.get("enrollment_total"),
            "AE_N": d.get("delta_ae_n"),
            "AE_Diff_Mean_pp": d.get("delta_ae_mean"),
            "WD_N": d.get("delta_wd_n"),
            "WD_Diff_Mean_pp": d.get("delta_wd_mean"),
            "Ctrl_WD_Excess_ge3pp_Pct": d.get("wd_ctrl_excess_ge3pp_pct"),
            "NonAdmin_N": d.get("abs_delta_nonadmin_n"),
            "Abs_NonAdmin_Median_pp": d.get("abs_delta_nonadmin_median"),
            "Abs_NonAdmin_ge5pp_Pct": d.get("ge5pp_pct"),
            "Abs_NonAdmin_ge10pp_Pct": d.get("ge10pp_pct"),
        })
    pd.DataFrame(t1_rows).to_csv(TAB_DIR / "Table1_Cohort_Censoring_Architecture.csv", index=False)

    t2_rows = []
    for lbl, r_d, reg_d, tp_d in [
        ("All Paired PFS/EFS + OS RCTs", mod2["pooled_rhr_all_paired"], mod2["surrogate_regression_all"], None),
        ("PFS-Positive RCTs (Overall)", mod2["pooled_rhr_pos_pfs"], None, mod3["trial_level_tipping_point"]["primary_cap100_abs"]),
        ("Open-Label RCTs", mod2["pooled_rhr_pos_by_masking"].get("Open-Label"), mod2["surrogate_regression_by_masking"].get("Open-Label"), mod3["trial_level_tipping_point"]["by_masking_cap100"].get("Open-Label")),
        ("Double/Multi-Blind RCTs", mod2["pooled_rhr_pos_by_masking"].get("Double/Multi-Blind"), mod2["surrogate_regression_by_masking"].get("Double/Multi-Blind"), mod3["trial_level_tipping_point"]["by_masking_cap100"].get("Double/Multi-Blind")),
        ("Modality: ICI", mod2["pooled_rhr_pos_by_modality"].get("ICI"), mod2["surrogate_regression_by_modality"].get("ICI"), mod3["trial_level_tipping_point"]["by_modality_cap100"].get("ICI")),
        ("Modality: Targeted/TKI", mod2["pooled_rhr_pos_by_modality"].get("Targeted/TKI"), mod2["surrogate_regression_by_modality"].get("Targeted/TKI"), mod3["trial_level_tipping_point"]["by_modality_cap100"].get("Targeted/TKI")),
        ("Modality: ADC", mod2["pooled_rhr_pos_by_modality"].get("ADC"), mod2["surrogate_regression_by_modality"].get("ADC"), mod3["trial_level_tipping_point"]["by_modality_cap100"].get("ADC")),
        ("Modality: Cytotoxic/Other", mod2["pooled_rhr_pos_by_modality"].get("Cytotoxic/Endocrine/Other"), mod2["surrogate_regression_by_modality"].get("Cytotoxic/Endocrine/Other"), mod3["trial_level_tipping_point"]["by_modality_cap100"].get("Cytotoxic/Endocrine/Other")),
    ]:
        t2_rows.append({
            "Stratum": lbl,
            "N_Trials_RHR": r_d["k"] if r_d else None,
            "Pooled_RHR": round(r_d["est"], 3) if r_d else None,
            "RHR_95CI": f"{r_d['ci_lo']:.3f}-{r_d['ci_hi']:.3f}" if r_d else "",
            "OS_Confirmed_Pct": r_d.get("os_confirmed_pct") if r_d else None,
            "Weighted_R2": reg_d["weighted_r2"] if reg_d else None,
            "STE_HR_PFS": reg_d["ste_hr_pfs"] if reg_d else None,
            "StressTest_PFS_Pos_N": tp_d["n_trials"] if tp_d else None,
            "Tipping_Flip_lam2p0_Pct": tp_d["flip_lam2p0_pct"] if tp_d else None,
            "Tipping_Flip_lam2p5_Pct": tp_d["flip_lam2p5_pct"] if tp_d else None,
        })
    pd.DataFrame(t2_rows).to_csv(TAB_DIR / "Table2_Surrogate_Attenuation_and_TippingPoint.csv", index=False)

    # Table 3: Regulatory Divergence & IPD Validation Summary
    t3_rows = []
    for ep in ("OS", "PFS/EFS/DFS", "ORR/pCR"):
        d = scb_by_ep[ep]
        t3_rows.append({
            "Domain": f"ESMO-MCBS v2.0 Ph3: {ep}",
            "N": d["n_ph3"],
            "Substantial_Benefit_Pct": d["substantial_ph3_pct"],
            "FDA_Only_Pct": d["fda_only_ph3_pct"],
            "Median_EMA_Lag_Days": d["median_lag_days"],
            "IQR_Days": f"{d['lag_iqr_lo']}-{d['lag_iqr_hi']}" if d["lag_iqr_lo"] is not None else "",
        })
    pd.DataFrame(t3_rows).to_csv(TAB_DIR / "Table3_Regulatory_Divergence_and_IPD_Validation.csv", index=False)

    # Additional Supplementary CSVs (S1, S3, S7)
    s1_rows = [{"Category": "Lineage", "Stratum": k, **v} for k, v in mod1["dual_by_lineage"].items()] + \
              [{"Category": "Era", "Stratum": k, **v} for k, v in mod1["dual_by_era"].items()] + \
              [{"Category": "Sponsor", "Stratum": k, **v} for k, v in mod1["dual_by_sponsor"].items()]
    pd.DataFrame(s1_rows).to_csv(TAB_DIR / "TableS1_Modality_Lineage_Dropout_Breakdown.csv", index=False)

    s3_rows = [{"Rho_Assumption": k, **v} for k, v in mod2["pooled_rhr_rho_sensitivity"].items()]
    pd.DataFrame(s3_rows).to_csv(TAB_DIR / "TableS3_Paired_HR_MetaRegression_Sensitivity.csv", index=False)

    s7_rows = [{"Modality": k, **v} for k, v in mod4["esmo_mcbs_v2_universe"]["by_modality_ph3"].items()]
    pd.DataFrame(s7_rows).to_csv(TAB_DIR / "TableS7_ESMO_MCBS_Downgrade_and_FDA_EMA_Lag.csv", index=False)

    print("\n=== ALL 4 MODULES COMPLETE & FROZEN IN _WORK/03_results/master_results.json ===")


if __name__ == "__main__":
    main()
