"""
Stage 2 - final 215-profile semantic audit file builder.

Creates one row per unique profile from the frozen final Stage 2
generation checkpoint. The flag column is a triage aid only:
all 215 notes must still be semantically reviewed.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE2_OUT_DIR = PROJECT_ROOT / "outputs" / "stage2_corrected"

CHECKPOINT_PATH = DEFAULT_STAGE2_OUT_DIR / "stage2_generation_checkpoint.jsonl"
AUDIT_OUT_PATH = DEFAULT_STAGE2_OUT_DIR / "stage2_final_215_semantic_audit.csv"


EXPECTED_PATTERN = re.compile(
    r"^\s*A\s+\d+(?:\.\d+)?-year-old\s+(?:male|female)\s+"
    r"(?:patient\s+)?(?:presents with|has)\s+"
    r"(?:a lesion located (?:on|at)\s+.+|an unknown lesion location)\.\s*$",
    re.IGNORECASE,
)


SOFT_FLAG_TERMS = [
    "may",
    "possibly",
    "likely",
    "appears",
    "seems",
    "further",
    "additional",
    "noted",
    "notable",
    "significant",
    "concern",
    "recommend",
    "advise",
    "should",
    "would",
    "could",
    "history of",
    "presenting also",
    "and also",
]


def format_age(age_value):
    value = float(age_value)
    if value.is_integer():
        return str(int(value))
    return str(value)


def flag_reason(row):
    note = str(row["clinical_note"]).strip()
    note_lower = note.lower()
    reasons = []

    if not EXPECTED_PATTERN.match(note):
        reasons.append("deviates_from_minimal_template")

    expected_age = f"{format_age(row['age'])}-year-old"
    if expected_age.lower() not in note_lower:
        reasons.append("age_literal_missing_or_changed")

    sex = str(row["sex"]).lower()
    if re.search(rf"\b{re.escape(sex)}\b", note_lower) is None:
        reasons.append("sex_missing_or_changed")

    site = str(row["site"]).lower()

    if site == "unknown":
        if "unknown" not in note_lower:
            reasons.append("unknown_site_not_preserved")
    elif site not in note_lower:
        reasons.append("site_missing_or_changed")

    soft_hits = sorted(
        term for term in SOFT_FLAG_TERMS
        if term.lower() in note_lower
    )

    if soft_hits:
        reasons.append("soft_terms:" + ",".join(soft_hits))

    sentence_endings = re.findall(r"[.!?]+", note)
    if len(sentence_endings) != 1:
        reasons.append("sentence_count_not_one")

    return "; ".join(reasons)


def main():
    records = []

    with CHECKPOINT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    assert len(records) == 215, (
        f"Expected 215 checkpoint entries, found {len(records)}"
    )

    assert all(r.get("status") == "valid" for r in records), (
        "Non-valid entry found in final checkpoint"
    )

    df = pd.DataFrame(records)[
        [
            "profile_id",
            "age",
            "sex",
            "site",
            "clinical_note",
            "status",
            "note_length_words",
        ]
    ]

    df = df.sort_values("profile_id").reset_index(drop=True)

    assert df["profile_id"].nunique() == 215, (
        "Expected 215 unique profile_id values"
    )

    df["flag"] = df.apply(flag_reason, axis=1)

    df.to_csv(AUDIT_OUT_PATH, index=False)

    flagged = df[df["flag"] != ""]

    print("Rows:", len(df))
    print("Unique profiles:", df["profile_id"].nunique())
    print("Non-valid statuses:", (df["status"] != "valid").sum())
    print(
        "Structurally flagged for priority review:",
        f"{len(flagged)} / {len(df)}"
    )
    print("Saved:", AUDIT_OUT_PATH)

    if len(flagged):
        print("\n--- FLAGGED ROWS ---")
        for _, row in flagged.iterrows():
            print(
                f"[profile_id={row['profile_id']}] "
                f"{row['flag']}"
            )
            print(" ", row["clinical_note"])
            print()

    print(
        "\nIMPORTANT: flags are only a triage aid. "
        "All 215 notes still require semantic review."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the final 215-profile Stage 2 semantic-audit CSV."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=CHECKPOINT_PATH,
        help="Path to stage2_generation_checkpoint.jsonl.",
    )
    parser.add_argument(
        "--audit-out-path",
        type=Path,
        default=AUDIT_OUT_PATH,
        help="Destination CSV for the semantic-audit table.",
    )
    args = parser.parse_args()

    CHECKPOINT_PATH = args.checkpoint_path.expanduser().resolve()
    AUDIT_OUT_PATH = args.audit_out_path.expanduser().resolve()
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    main()
