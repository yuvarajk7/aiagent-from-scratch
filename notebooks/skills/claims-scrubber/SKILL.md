---
name: claims-scrubber
description: Validate (scrub) a batch of medical claims in CSV form before payer submission. Flags invalid CPT/HCPCS and ICD-10 codes, bad NPIs, missing fields, duplicates, timely-filing violations and modifier misuse, then writes a denial-risk report. Use when the user asks to scrub, validate, audit or check claims for denial risk.
---

# Claims Scrubber

Pre-submission claim validation. Pure Python standard library, so nothing needs installing.

## Files
- `scripts/scrub_claims.py`: the scrubbing engine (import it, or run it as a CLI)

## Input CSV columns
`claim_id, patient_id, payer, dos, submit_date, cpt, modifier, icd10, npi, charge`
- Dates are `YYYY-MM-DD`. `modifier` may be empty.

## Usage from Python (preferred, use execute_python)
```python
import sys
sys.path.insert(0, "/home/user/skills/claims-scrubber/scripts")
from scrub_claims import load_claims, scrub_claims, summarize, write_report

claims = load_claims("/home/user/claims.csv")
issues = scrub_claims(claims)
write_report(issues, "/home/user/scrub_report.csv")
print(summarize(claims, issues))
```

## Usage from the shell (use bash_tool)
```bash
python /home/user/skills/claims-scrubber/scripts/scrub_claims.py /home/user/claims.csv --out /home/user/scrub_report.csv
```
This prints the summary as JSON.

## Rules
| Code | Severity | Meaning |
|---|---|---|
| MISSING_FIELD | error | A required column is empty |
| INVALID_CPT | error | Not a 5-char CPT (`99213`, `0001F`) or HCPCS (`J1100`) |
| INVALID_ICD10 | error | Not a valid ICD-10-CM pattern (`E11.9`, `I10`) |
| INVALID_NPI | error | Not 10 digits, or fails the NPI Luhn check |
| DOS_AFTER_SUBMIT | error | Date of service is after the submission date |
| TIMELY_FILING | error | Submitted past the payer's filing limit (Medicare 365 days, others 90) |
| NONPOSITIVE_CHARGE | error | Charge is zero, negative or not a number |
| DUPLICATE_CLAIM | warning | Same patient + CPT + date of service appears more than once |
| MODIFIER_25_MISUSE | warning | Modifier 25 on a non-E/M code (E/M is 99202–99499) |

## Summary output
`summarize()` returns a dict with `total_claims`, `clean_claims`, `claims_with_errors`,
`claims_with_warnings`, `clean_rate`, `charges_at_risk` and `issues_by_code`.
Report the clean rate, the charges at risk and the top issue types to the user.
