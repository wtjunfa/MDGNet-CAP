# -*- coding: utf-8 -*-
"""Build the ATC3 drug - target gene bipartite network.

Data sources:
  - ChEMBL REST API: molecules classified under each ATC3 code (cached).
  - Open Targets Platform GraphQL API (v26.9): drug mechanisms of action and
    their target genes (approved gene symbols) for the ChEMBL molecules.

Outputs (under data/mimic-iv/):
  - drug_target_network.pkl
  - drug_target_coverage.csv
  - drug_target_edges.csv
  - drug_target_stats.json
Raw API responses are cached in data/mimic-iv/drug_target_cache/.
"""
import csv
import json
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict

import dill
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data", "mimic-iv")
CACHE_DIR = os.path.join(DATA_DIR, "drug_target_cache")
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
USER_AGENT = "MDGNet-research/1.0 (academic use)"

REL_NAMES = ["enzyme", "transporter", "other"]
REL_TO_ID = {n: i for i, n in enumerate(REL_NAMES)}


def _post_json(url, payload, retries=5, sleep_s=2.0):
    last_err = None
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json", "User-Agent": USER_AGENT}
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as err:  # noqa: BLE001
            last_err = err
            time.sleep(sleep_s * (attempt + 1))
    raise RuntimeError(f"POST failed: {url}: {last_err}")


def _get_json(url, retries=4, sleep_s=1.5):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as err:  # noqa: BLE001
            last_err = err
            time.sleep(sleep_s * (attempt + 1))
    raise RuntimeError(f"GET failed: {url}: {last_err}")


def _molecules_for_atc3(code):
    cache_name = f"molecules_{code}.json"
    path = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    items = []
    offset = 0
    while True:
        url = (
            f"{CHEMBL_API}/molecule.json?atc_classifications__level3={urllib.parse.quote(code)}"
            f"&limit=1000&offset={offset}"
        )
        data = _get_json(url)
        batch = data.get("molecules", [])
        items.extend(batch)
        total = data["page_meta"]["total_count"]
        offset += len(batch)
        if offset >= total or not batch:
            break
    slim = [
        {
            "molecule_chembl_id": m["molecule_chembl_id"],
            "pref_name": m.get("pref_name"),
            "max_phase": m.get("max_phase"),
            "molecule_type": m.get("molecule_type"),
            "atc_classifications": m.get("atc_classifications", []),
        }
        for m in items
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(slim, f)
    return slim


def _fetch_opentargets(mol_ids):
    """Query Open Targets in batches of 100 aliases; cache full mapping."""
    path = os.path.join(CACHE_DIR, "opentargets_mechanisms.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    out = {}
    batch_size = 100
    for start in range(0, len(mol_ids), batch_size):
        batch = mol_ids[start : start + batch_size]
        parts = []
        for i, mid in enumerate(batch):
            parts.append(
                f'd{i}: drug(chemblId:"{mid}") {{ id name '
                f'mechanismsOfAction {{ rows {{ mechanismOfAction actionType '
                f'targets {{ id approvedSymbol }} }} }} }}'
            )
        query = "{ " + " ".join(parts) + " }"
        resp = _post_json(OT_URL, {"query": query})
        if resp.get("errors"):
            raise RuntimeError(f"Open Targets errors: {resp['errors'][:2]}")
        data = resp.get("data") or {}
        for i, mid in enumerate(batch):
            node = data.get(f"d{i}")
            if not node:
                out[mid] = {"name": None, "mechanisms": []}
                continue
            rows = (node.get("mechanismsOfAction") or {}).get("rows") or []
            mechs = []
            for row in rows:
                targets = [
                    {"id": t.get("id"), "symbol": t.get("approvedSymbol")}
                    for t in (row.get("targets") or [])
                    if t.get("approvedSymbol")
                ]
                if targets:
                    mechs.append(
                        {
                            "mechanism": row.get("mechanismOfAction"),
                            "action": row.get("actionType"),
                            "targets": targets,
                        }
                    )
            out[mid] = {"name": node.get("name"), "mechanisms": mechs}
        print(f"  Open Targets {min(start + batch_size, len(mol_ids))}/{len(mol_ids)}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def _relation_type(gene):
    g = (gene or "").upper()
    if g.startswith("CYP"):
        return "enzyme"
    if g.startswith("ABC") or g.startswith("SLC"):
        return "transporter"
    return "other"


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    voc = dill.load(open(os.path.join(DATA_DIR, "voc_final.pkl"), "rb"))
    med_voc = voc["med_voc"]
    atc3_codes = [med_voc.idx2word[i] for i in range(len(med_voc.idx2word))]
    print(f"ATC3 codes: {len(atc3_codes)}")

    atc3_molecules = {}
    molecule_ids = set()
    for i, code in enumerate(atc3_codes):
        mols = _molecules_for_atc3(code)
        atc3_molecules[code] = [m["molecule_chembl_id"] for m in mols]
        molecule_ids.update(atc3_molecules[code])
    molecule_ids = sorted(molecule_ids)
    print(f"Unique ChEMBL molecules: {len(molecule_ids)}")

    ot = _fetch_opentargets(molecule_ids)
    with_mech = sum(1 for v in ot.values() if v.get("mechanisms"))
    print(f"Open Targets drugs with mechanisms: {with_mech}/{len(molecule_ids)}")

    edge_mols = defaultdict(set)
    mech_examples = defaultdict(list)
    for code in atc3_codes:
        for mid in atc3_molecules[code]:
            info = ot.get(mid) or {}
            for mech in info.get("mechanisms") or []:
                for t in mech.get("targets") or []:
                    gene = t.get("symbol")
                    if not gene:
                        continue
                    rel = _relation_type(gene)
                    key = (code, gene, rel)
                    edge_mols[key].add(mid)
                    if len(mech_examples[key]) < 3:
                        ex = mech.get("mechanism") or mech.get("action") or ""
                        if ex and ex not in mech_examples[key]:
                            mech_examples[key].append(ex)

    genes = sorted({k[1] for k in edge_mols})
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    n_drug = len(atc3_codes)
    n_gene = len(genes)
    print(f"Edges: {len(edge_mols)}, genes: {n_gene}")

    A_rel = np.zeros((len(REL_NAMES), n_drug, n_gene), dtype=np.float32)
    edge_rows = []
    for (code, gene, rel), mols in edge_mols.items():
        di = atc3_codes.index(code)
        gi = gene_to_idx[gene]
        w = float(len(mols))
        A_rel[REL_TO_ID[rel], di, gi] = w
        edge_rows.append(
            {
                "atc3": code,
                "gene": gene,
                "relation": rel,
                "n_molecules": len(mols),
                "examples": "; ".join(mech_examples[(code, gene, rel)]),
            }
        )
    A_dt = A_rel.sum(axis=0)
    has_target = (A_dt.sum(axis=1) > 0).astype(np.float32)

    coverage_rows = []
    for i, code in enumerate(atc3_codes):
        gene_set = sorted({k[1] for k in edge_mols if k[0] == code})
        coverage_rows.append(
            {
                "atc3": code,
                "n_molecules_chembl": len(atc3_molecules[code]),
                "n_genes": len(gene_set),
                "n_edges": int((A_dt[i] > 0).sum()),
                "has_target": int(has_target[i]),
                "genes": ";".join(gene_set),
            }
        )

    out = {
        "atc3_codes": atc3_codes,
        "gene_names": genes,
        "relation_names": REL_NAMES,
        "A_dt": A_dt,
        "A_dt_rel": A_rel,
        "has_target": has_target,
        "source": "ChEMBL ATC3 classifications + Open Targets Platform v26.9 drug mechanisms/targets",
        "n_drugs": n_drug,
        "n_genes": n_gene,
        "n_edges": len(edge_mols),
        "coverage": {
            "drugs_with_target": int(has_target.sum()),
            "drugs_without_target": int(n_drug - has_target.sum()),
            "avg_genes_per_drug": float(A_dt.astype(bool).sum(axis=1).mean()),
            "median_genes_per_drug": float(np.median(A_dt.astype(bool).sum(axis=1))),
            "missing_codes": [c for c, h in zip(atc3_codes, has_target) if h == 0],
        },
    }
    with open(os.path.join(DATA_DIR, "drug_target_network.pkl"), "wb") as f:
        dill.dump(out, f)

    with open(os.path.join(DATA_DIR, "drug_target_coverage.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(coverage_rows[0].keys()))
        w.writeheader()
        w.writerows(coverage_rows)
    with open(os.path.join(DATA_DIR, "drug_target_edges.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["atc3", "gene", "relation", "n_molecules", "examples"])
        w.writeheader()
        w.writerows(sorted(edge_rows, key=lambda r: (r["atc3"], -r["n_molecules"], r["gene"])))
    with open(os.path.join(DATA_DIR, "drug_target_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out["coverage"], f, ensure_ascii=False, indent=2)

    print("Coverage:", json.dumps(out["coverage"], ensure_ascii=False))
    print("Relation edge counts:", {REL_NAMES[r]: int((A_rel[r] > 0).sum()) for r in range(len(REL_NAMES))})


if __name__ == "__main__":
    main()
