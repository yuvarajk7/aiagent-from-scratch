"""Pre-submission medical claims scrubber (standard library only)."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import date

REQUIRED = ["claim_id", "patient_id", "payer", "dos", "submit_date", "cpt", "icd10", "npi", "charge"]
CPT_RE = re.compile(r"^(\d{4}[0-9FT]|[A-V]\d{4})$")
ICD10_RE = re.compile(r"^[A-TV-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")
FILING_LIMIT_DAYS = {"medicare": 365}
DEFAULT_FILING_LIMIT = 90
SEVERITY = {
    "DUPLICATE_CLAIM": "warning",
    "MODIFIER_25_MISUSE": "warning",
}


def load_claims(path: str) -> list[dict]:
    """Read claims from a CSV file into a list of dicts (values stripped)."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def npi_is_valid(npi: str) -> bool:
    """Check a 10-digit NPI with the Luhn algorithm (prefix 80840)."""
    if not re.fullmatch(r"\d{10}", npi):
        return False
    digits = [int(d) for d in "80840" + npi]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _issue(claim: dict, code: str, detail: str) -> dict:
    return {
        "claim_id": claim.get("claim_id", ""),
        "code": code,
        "severity": SEVERITY.get(code, "error"),
        "detail": detail,
        "charge": claim.get("charge", ""),
    }


def scrub_claims(claims: list[dict]) -> list[dict]:
    """Apply all scrubbing rules and return a list of issues."""
    issues: list[dict] = []
    seen = Counter((c.get("patient_id"), c.get("cpt"), c.get("dos")) for c in claims)

    for c in claims:
        for field in REQUIRED:
            if not c.get(field):
                issues.append(_issue(c, "MISSING_FIELD", f"'{field}' is empty"))

        cpt = c.get("cpt", "")
        if cpt and not CPT_RE.match(cpt):
            issues.append(_issue(c, "INVALID_CPT", f"'{cpt}' is not a valid CPT/HCPCS code"))

        icd = c.get("icd10", "").upper()
        if icd and not ICD10_RE.match(icd):
            issues.append(_issue(c, "INVALID_ICD10", f"'{icd}' is not a valid ICD-10-CM code"))

        npi = c.get("npi", "")
        if npi and not npi_is_valid(npi):
            issues.append(_issue(c, "INVALID_NPI", f"'{npi}' fails NPI validation"))

        dos, submitted = _parse_date(c.get("dos", "")), _parse_date(c.get("submit_date", ""))
        if dos and submitted:
            if dos > submitted:
                issues.append(_issue(c, "DOS_AFTER_SUBMIT", f"DOS {dos} is after submission {submitted}"))
            else:
                limit = FILING_LIMIT_DAYS.get(c.get("payer", "").lower(), DEFAULT_FILING_LIMIT)
                age = (submitted - dos).days
                if age > limit:
                    issues.append(_issue(c, "TIMELY_FILING", f"{age} days old; {c.get('payer')} limit is {limit}"))

        try:
            if float(c.get("charge") or "nan") <= 0:
                raise ValueError
        except ValueError:
            if c.get("charge"):
                issues.append(_issue(c, "NONPOSITIVE_CHARGE", f"charge '{c.get('charge')}' is invalid"))

        if seen[(c.get("patient_id"), cpt, c.get("dos"))] > 1:
            issues.append(_issue(c, "DUPLICATE_CLAIM", f"duplicate of patient/CPT/DOS {c.get('patient_id')}/{cpt}/{c.get('dos')}"))

        if c.get("modifier") == "25" and not (cpt.isdigit() and 99202 <= int(cpt) <= 99499):
            issues.append(_issue(c, "MODIFIER_25_MISUSE", f"modifier 25 on non-E/M code {cpt}"))

    return issues


def summarize(claims: list[dict], issues: list[dict]) -> dict:
    """Aggregate issues into a denial-risk summary."""
    error_ids = {i["claim_id"] for i in issues if i["severity"] == "error"}
    warning_ids = {i["claim_id"] for i in issues if i["severity"] == "warning"}
    flagged = error_ids | warning_ids

    def _charge(c: dict) -> float:
        try:
            return max(float(c.get("charge") or 0), 0.0)
        except ValueError:
            return 0.0

    at_risk = sum(_charge(c) for c in claims if c.get("claim_id") in error_ids)
    total = len(claims)
    clean = sum(1 for c in claims if c.get("claim_id") not in flagged)
    return {
        "total_claims": total,
        "clean_claims": clean,
        "claims_with_errors": len(error_ids),
        "claims_with_warnings": len(warning_ids - error_ids),
        "clean_rate": round(clean / total, 3) if total else 0.0,
        "charges_at_risk": round(at_risk, 2),
        "issues_by_code": dict(Counter(i["code"] for i in issues).most_common()),
    }


def write_report(issues: list[dict], path: str) -> str:
    """Write issues to a CSV report and return its path."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["claim_id", "code", "severity", "detail", "charge"])
        writer.writeheader()
        writer.writerows(issues)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrub a claims CSV before submission.")
    parser.add_argument("input")
    parser.add_argument("--out", default="scrub_report.csv")
    args = parser.parse_args()
    claims = load_claims(args.input)
    issues = scrub_claims(claims)
    write_report(issues, args.out)
    print(json.dumps(summarize(claims, issues), indent=2))
