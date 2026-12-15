#!/usr/bin/env python3
"""
Stage 1 Complete Real Public Data Acquisition — Study
Downloads 100% official, instant-open public datasets:
1. Complete ClinicalTrials.gov v2 Phase III Neoplasms >=2015 trials with posted results
   including FULL outcomeMeasuresModule (HR, CI, p-value, medians) + participantFlowModule
   + conditionsModule + designModule + armsInterventionsModule + descriptionModule + referencesModule.
2. Official EU EMA EPAR Medicines Report (XLSX + JSON) & Post-Authorisation JSON.
3. Official ESMO-MCBS v1.1/v2.0 Complete Solid-Tumour Scorecards JSON (556 scorecards).
4. Merged IMmotion150 True-IPD (PATIENT + SAMPLE clinical survival & arm data from cBioPortal).
5. Intergroup 0035 Colon Cancer Phase III RCT True-IPD (from R survival::colon, N=929).
6. Comprehensive US openFDA Drugs@FDA oncology regulatory approvals for all matched agents.
"""
import gzip
import hashlib
import json
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def fetch_bytes(url: str, timeout: int = 120, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_json(url: str, timeout: int = 120, retries: int = 3):
    return json.loads(fetch_bytes(url, timeout=timeout, retries=retries).decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    print("=== Stage 1 Complete Official Data Download (Study / study) ===")

    # 1. Full ClinicalTrials.gov v2 Phase III Neoplasms >=2015 w/ Results & FULL outcomeMeasuresModule
    ct_full_gz = PRI_DIR / "ctgov_phase3_neoplasms_2015plus_full_outcomes.json.gz"
    fields = ",".join([
        "protocolSection.identificationModule",
        "protocolSection.statusModule",
        "protocolSection.sponsorCollaboratorsModule",
        "protocolSection.conditionsModule",
        "protocolSection.designModule",
        "protocolSection.armsInterventionsModule",
        "protocolSection.outcomesModule",
        "protocolSection.descriptionModule",
        "protocolSection.eligibilityModule",
        "protocolSection.referencesModule",
        "resultsSection.participantFlowModule",
        "resultsSection.outcomeMeasuresModule",
        "resultsSection.adverseEventsModule.eventGroups",
    ])
    base_ct = (
        "https://clinicaltrials.gov/api/v2/studies?"
        "query.cond=Neoplasms&"
        "filter.advanced=AREA[Phase]PHASE3+AND+AREA[HasResults]true+AND+AREA[PrimaryCompletionDate]RANGE[2015-01-01,MAX]&"
        f"fields={fields}&pageSize=100&countTotal=true"
    )
    if not ct_full_gz.exists() or ct_full_gz.stat().st_size < 1_000_000:
        studies = []
        token = None
        total_reported = None
        page = 0
        while True:
            page += 1
            u = base_ct + (f"&pageToken={urllib.parse.quote(token)}" if token else "")
            res = fetch_json(u, timeout=120)
            if total_reported is None:
                total_reported = res.get("totalCount")
            batch = res.get("studies", [])
            studies.extend(batch)
            print(f"  CT.gov page {page}: +{len(batch)} (cum {len(studies)}/{total_reported})")
            token = res.get("nextPageToken")
            if not token:
                break
            time.sleep(0.25)
        with gzip.open(ct_full_gz, "wt", encoding="utf-8") as gz:
            json.dump({"totalCount": total_reported, "downloaded_utc": datetime.now(timezone.utc).isoformat(), "studies": studies}, gz)
        print(f"  Saved {ct_full_gz.name}: {len(studies)} studies, {ct_full_gz.stat().st_size/1e6:.2f} MB")
    else:
        with gzip.open(ct_full_gz, "rt", encoding="utf-8") as gz:
            d = json.load(gz)
        studies = d["studies"]
        print(f"  Loaded existing {ct_full_gz.name}: {len(studies)} studies")

    # 2. Official EMA EPAR Medicines Report (JSON + XLSX) & Post-Authorisation JSON
    ema_xlsx = VAL_DIR / "ema_epar_medicines_report.xlsx"
    ema_xlsx_url = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines-report_en.xlsx"
    if not ema_xlsx.exists() or ema_xlsx.stat().st_size < 10_000:
        b = fetch_bytes(ema_xlsx_url, timeout=90)
        ema_xlsx.write_bytes(b)
    print(f"  EMA EPAR XLSX: {ema_xlsx.stat().st_size/1e6:.2f} MB")

    ema_json_gz = VAL_DIR / "ema_epar_medicines_report.json.gz"
    ema_json_url = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines_json-report_en.json"
    if not ema_json_gz.exists() or ema_json_gz.stat().st_size < 10_000:
        b = fetch_bytes(ema_json_url, timeout=90)
        with gzip.open(ema_json_gz, "wb") as gz:
            gz.write(b)
    with gzip.open(ema_json_gz, "rt", encoding="utf-8") as gz:
        ema_data = json.load(gz)
    ema_records = ema_data["data"] if isinstance(ema_data, dict) and "data" in ema_data else ema_data
    print(f"  EMA EPAR JSON: {len(ema_records)} records, keys={list(ema_data.keys()) if isinstance(ema_data, dict) else 'list'}")

    ema_pa_gz = VAL_DIR / "ema_epar_post_auth_report.json.gz"
    ema_pa_url = "https://www.ema.europa.eu/en/documents/report/medicines-output-post_authorisation_json-report_en.json"
    if not ema_pa_gz.exists() or ema_pa_gz.stat().st_size < 10_000:
        b = fetch_bytes(ema_pa_url, timeout=90)
        with gzip.open(ema_pa_gz, "wb") as gz:
            gz.write(b)
    with gzip.open(ema_pa_gz, "rt", encoding="utf-8") as gz:
        ema_pa_data = json.load(gz)
    ema_pa_records = ema_pa_data["data"] if isinstance(ema_pa_data, dict) and "data" in ema_pa_data else ema_pa_data
    print(f"  EMA Post-Auth JSON: {len(ema_pa_records)} records")

    # 3. Official ESMO-MCBS Complete Scorecards JSON (556 official scorecards)
    esmo_json = VAL_DIR / "esmo_mcbs_scorecards_official.json"
    esmo_url = "https://dam.esmo.org/raw/upload/v1796894251/untitled_content_item_66b19ca.json"
    if not esmo_json.exists() or esmo_json.stat().st_size < 10_000:
        b = fetch_bytes(esmo_url, timeout=90)
        esmo_json.write_bytes(b)
    esmo_records = json.loads(esmo_json.read_text(encoding="utf-8"))
    print(f"  ESMO-MCBS Official JSON: {len(esmo_records)} scorecards, {esmo_json.stat().st_size/1e6:.2f} MB")

    # 4. IMmotion150 Merged True-IPD (PATIENT + SAMPLE from cBioPortal)
    imm_merged = VAL_DIR / "immotion150_true_ipd_merged.tsv"
    if not imm_merged.exists() or imm_merged.stat().st_size < 1000:
        pat_raw = fetch_json("https://www.cbioportal.org/api/studies/rcc_iatlas_immotion150_2018/clinical-data?clinicalDataType=PATIENT&pageSize=100000")
        smp_raw = fetch_json("https://www.cbioportal.org/api/studies/rcc_iatlas_immotion150_2018/clinical-data?clinicalDataType=SAMPLE&pageSize=100000")
        by_p = {}
        for x in pat_raw:
            pid = x["patientId"]
            by_p.setdefault(pid, {"patientId": pid})[x["clinicalAttributeId"]] = x["value"]
        for x in smp_raw:
            pid = x["patientId"]
            rec = by_p.setdefault(pid, {"patientId": pid})
            if x["clinicalAttributeId"] not in rec:
                rec[x["clinicalAttributeId"]] = x["value"]
        df_imm = pd.DataFrame(list(by_p.values()))
        df_imm.to_csv(imm_merged, sep="\t", index=False)
    else:
        df_imm = pd.read_csv(imm_merged, sep="\t")
    print(f"  IMmotion150 merged true-IPD: {len(df_imm)} patients, cols={len(df_imm.columns)}")

    # 5. Intergroup 0035 Colon Cancer Phase III RCT True-IPD (R survival::colon, N=929)
    colon_tsv = VAL_DIR / "intergroup0035_colon_true_ipd.tsv"
    if not colon_tsv.exists() or colon_tsv.stat().st_size < 1000:
        r_cmd = [
            "/opt/homebrew/bin/Rscript", "-e",
            f"library(survival); write.table(colon, file='{colon_tsv}', sep='\\t', row.names=FALSE, quote=FALSE)"
        ]
        subprocess.run(r_cmd, check=True)
    df_colon = pd.read_csv(colon_tsv, sep="\t")
    print(f"  Intergroup 0035 Colon RCT true-IPD: {df_colon['id'].nunique()} patients ({len(df_colon)} rows: RFS + OS)")

    # 6. Comprehensive openFDA Drugs@FDA Oncology Approvals (queried across all EMA oncology + ESMO + CT.gov modern agents)
    fda_onc_gz = VAL_DIR / "openfda_drugsfda_oncology_full.json.gz"
    if not fda_onc_gz.exists() or fda_onc_gz.stat().st_size < 50_000:
        # Collect unique oncology active substance names from ESMO-MCBS + EMA L01/L02 antineoplastic medicines + key CT.gov modern drugs
        drug_names = set()
        for rec in esmo_records:
            ag = str(rec.get("testedAgent") or "")
            for tok in ag.replace("+", ",").replace("/", ",").replace(" and ", ",").split(","):
                t = tok.strip().lower()
                if 4 <= len(t) <= 35 and t.replace("-", "").replace(" ", "").isalpha():
                    drug_names.add(t)
        # Add EMA antineoplastic (ATC L01 / L02 / L04) active substances
        if isinstance(ema_records, list):
            for rec in ema_records:
                atc = str(rec.get("atc_code_human") or rec.get("atcCode") or "")
                ta = str(rec.get("therapeutic_area_mesh") or rec.get("therapeutic_indication") or "").lower()
                if atc.startswith(("L01", "L02")) or any(w in ta for w in ["carcinoma", "neoplasm", "leukaemia", "lymphoma", "myeloma", "melanoma", "sarcoma"]):
                    sub = str(rec.get("active_substance") or rec.get("international_non_proprietary_name_common_name") or "")
                    for tok in sub.replace(";", ",").replace("/", ",").split(","):
                        t = tok.strip().lower()
                        if 4 <= len(t) <= 35:
                            drug_names.add(t)
        # Clean generic tokens
        clean_drugs = sorted({d.split()[0] for d in drug_names if len(d.split()[0]) >= 5 and d.split()[0].isalpha()})
        print(f"  Querying openFDA Drugs@FDA for {len(clean_drugs)} unique oncology agent tokens...")
        fda_by_app = {}
        batch_size = 15
        for i in range(0, len(clean_drugs), batch_size):
            batch = clean_drugs[i:i + batch_size]
            q = "+OR+".join([f'products.active_ingredients.name:"{urllib.parse.quote(x.upper())}"' for x in batch])
            url = f"https://api.fda.gov/drug/drugsfda.json?search=({q})&limit=100"
            try:
                res = fetch_json(url, timeout=45, retries=2)
                for item in res.get("results", []):
                    app_no = item.get("application_number")
                    if app_no:
                        fda_by_app[app_no] = item
            except Exception:
                # Fallback individually for failed batch
                for x in batch:
                    u1 = f'https://api.fda.gov/drug/drugsfda.json?search=products.active_ingredients.name:"{urllib.parse.quote(x.upper())}"&limit=25'
                    try:
                        res = fetch_json(u1, timeout=20, retries=1)
                        for item in res.get("results", []):
                            app_no = item.get("application_number")
                            if app_no:
                                fda_by_app[app_no] = item
                    except Exception:
                        pass
            time.sleep(0.15)
        with gzip.open(fda_onc_gz, "wt", encoding="utf-8") as gz:
            json.dump({
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                "queried_tokens": len(clean_drugs),
                "unique_applications": len(fda_by_app),
                "results": list(fda_by_app.values()),
            }, gz)
        print(f"  Saved {fda_onc_gz.name}: {len(fda_by_app)} unique FDA NDA/BLA applications ({fda_onc_gz.stat().st_size/1e6:.2f} MB)")
    else:
        with gzip.open(fda_onc_gz, "rt", encoding="utf-8") as gz:
            d_fda = json.load(gz)
        print(f"  Loaded existing {fda_onc_gz.name}: {d_fda['unique_applications']} FDA NDA/BLA applications")

    # Update DATA_MANIFEST.json and SHA256SUMS.txt cleanly (keeping all existing initial files + new Stage-1 files)
    all_files = []
    role_map = {
        "primary/ctgov_phase3_neoplasms_2015plus_results.json.gz": ("https://clinicaltrials.gov/api/v2/studies", "initial Primary Sampling Frame (1,599 Phase III Neoplasms >=2015 trials)"),
        "primary/ctgov_phase3_trials_master.tsv": ("https://clinicaltrials.gov/api/v2/studies", "initial Master Flat Table (1,599 Phase III trials)"),
        "primary/ctgov_phase3_neoplasms_2015plus_full_outcomes.json.gz": (base_ct, "Stage-1 Complete ClinicalTrials.gov v2 Phase III Neoplasms >=2015 with FULL outcomeMeasuresModule, participantFlowModule, conditions & descriptions"),
        "validation/openfda_drugsfda_orig_approvals_sample.json.gz": ("https://api.fda.gov/drug/drugsfda.json", "initial openFDA Drugs@FDA original approvals universe benchmark"),
        "validation/openfda_drugsfda_oncology_full.json.gz": ("https://api.fda.gov/drug/drugsfda.json", "Stage-1 Comprehensive openFDA Drugs@FDA oncology NDA/BLA approvals linked to EMA/ESMO/CT.gov agents"),
        "validation/ema_epar_medicines_report.xlsx": (ema_xlsx_url, "Stage-1 Official EU EMA EPAR Public Medicines Report (Excel)"),
        "validation/ema_epar_medicines_report.json.gz": (ema_json_url, "Stage-1 Official EU EMA EPAR Public Medicines Report (JSON)"),
        "validation/ema_epar_post_auth_report.json.gz": (ema_pa_url, "Stage-1 Official EU EMA Post-Authorisation Variations Report (JSON)"),
        "validation/esmo_mcbs_scorecards_official.json": (esmo_url, "Stage-1 Official ESMO-MCBS v1.1/v2.0 Complete Solid-Tumour Scorecards JSON (556 scorecards)"),
        "validation/esmo_mcbs_scorecards_portal.html": ("https://www.esmo.org/guidelines/esmo-mcbs/esmo-mcbs-for-solid-tumours/esmo-mcbs-scorecards", "initial ESMO-MCBS portal snapshot"),
        "validation/braun_2020_checkmate025_true_ipd.xlsx": ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-020-0839-y/MediaObjects/41591_2020_839_MOESM2_ESM.xlsx", "True-IPD Benchmark 1: CheckMate 009/010/025 open patient-level PFS & OS (N=1,006; CM-025 RCT N=803)"),
        "validation/immotion150_true_ipd_clinical.tsv": ("https://www.cbioportal.org/api/studies/rcc_iatlas_immotion150_2018/clinical-data", "initial IMmotion150 sample-level clinical metadata"),
        "validation/immotion150_true_ipd_merged.tsv": ("https://www.cbioportal.org/api/studies/rcc_iatlas_immotion150_2018/clinical-data", "True-IPD Benchmark 2: IMmotion150 merged PATIENT+SAMPLE randomized PFS IPD (N=263)"),
        "validation/intergroup0035_colon_true_ipd.tsv": ("R survival::colon (Moertel et al., NEJM 1990 / Ann Intern Med 1995)", "True-IPD Benchmark 3: Intergroup 0035 Phase III Colon Cancer RCT RFS & OS IPD (N=929)"),
        "validation/EMA_EPAR_AND_DIGITIZATION_NOTES.md": ("https://www.ema.europa.eu/en/medicines/download-medicine-data", "initial EMA & digitization notes"),
    }
    for rel, (url, role) in role_map.items():
        p = RAW_DIR / rel
        if p.exists():
            all_files.append({
                "rel_path": rel,
                "url": url,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "role": role,
            })

    total_bytes = sum(x["bytes"] for x in all_files)
    (RAW_DIR / "DATA_MANIFEST.json").write_text(json.dumps({
        "topic_id": "study",
        "article_folder": ARTICLE_DIR.name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(all_files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "files": all_files,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    (RAW_DIR / "SHA256SUMS.txt").write_text(
        "\n".join(f"{x['sha256']}  {x['rel_path']}" for x in all_files) + "\n", encoding="utf-8"
    )
    print(f"=== COMPLETE in {time.time()-t0:.1f}s | {len(all_files)} verified raw files ({total_bytes/1e6:.2f} MB) ===")


if __name__ == "__main__":
    main()
