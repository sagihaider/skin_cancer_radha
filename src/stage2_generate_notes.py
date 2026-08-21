"""
Corrected Stage 2 (v2) — target-free synthetic clinical note generation.

Fixes applied over v1:
  - Loads GROQ_API_KEY from a .env file explicitly (edit ENV_PATH below)
  - API-level retry with 429/exception backoff, separate from content-validation retry
  - Checkpoint/resume: already-generated profiles are skipped on rerun
  - Hard failure gate: if ANY profile ends NEEDS_MANUAL_REVIEW, the script
    STOPS and does not write the final train/val/SIIM CSVs
  - validate_note() rejects empty/too-short notes, not just prohibited terms
  - No age rounding — imputed numeric age is preserved as-is, only
    formatted for the prompt string
  - note_length now counts words (matches historical Stage 2 convention)
  - Explicit count / duplicate-ID / alignment assertions before and after generation

EDIT BEFORE RUNNING:
  - TRAIN_METADATA_PATH / VAL_METADATA_PATH / SIIM_METADATA_PATH -> your real paths
  - ENV_PATH -> your real .env location (containing GROQ_API_KEY=...)
  - REQUEST_DELAY_SECONDS / RATE_LIMIT_BACKOFF_SECONDS -> your actual Groq tier limits.
    The defaults below are conservative placeholders, not verified figures for
    your account — confirm your real rate limit before a full run.
  - EXPECTED_TRAIN_ROWS / EXPECTED_VAL_ROWS / EXPECTED_SIIM_ROWS -> your real counts

Requires: pip install groq pandas python-dotenv --break-system-packages
"""

import os
import re
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# ============================== CONFIG ==============================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "isic-dicm-17k"
DEFAULT_SIIM_DIR = PROJECT_ROOT / "data" / "siim-isic-melanoma-classification"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "stage2_corrected"

TRAIN_METADATA_PATH = DEFAULT_DATA_DIR / "train-set-metadata.csv"
VAL_METADATA_PATH = DEFAULT_DATA_DIR / "valid-set-metadata.csv"
SIIM_METADATA_PATH = DEFAULT_SIIM_DIR / "test.csv"
ENV_PATH = DEFAULT_ENV_PATH

# Official split sizes used by the dissertation experiments.
EXPECTED_TRAIN_ROWS = 15098
EXPECTED_VAL_ROWS = 1962
EXPECTED_SIIM_ROWS = 10982

OUT_DIR = DEFAULT_OUT_DIR
PILOT_CHECKPOINT_PATH = OUT_DIR / "stage2_pilot_checkpoint.jsonl"
CHECKPOINT_PATH = OUT_DIR / "stage2_generation_checkpoint.jsonl"

GROQ_MODEL = "llama-3.1-8b-instant"     # historical verified model — confirm still current for your account
TEMPERATURE = 0.2                        # freeze after manual pilot review; do not retune later
TOP_P = 1.0
MAX_TOKENS = 120
MIN_WORDS = 6                            # reject notes shorter than this
MAX_WORDS = 25

MAX_CONTENT_RETRIES = 3                  # retries for prohibited-term / too-short notes
MAX_API_RETRIES = 5                      # retries for network / rate-limit errors
# Inherited from the historical working Stage 2 pipeline (verified to run successfully
# with these values), NOT confirmed as Groq's current official tier limits for this account.
REQUEST_DELAY_SECONDS = 6
RATE_LIMIT_BACKOFF_SECONDS = 65

AGE_COL_CANDIDATES = ["age_approx", "age"]
SEX_COL_CANDIDATES = ["sex"]
SITE_COL_CANDIDATES = ["anatom_site_general", "anatom_site_general_challenge"]
ID_COL_CANDIDATES = ["record_id", "isic_id", "image_name"]

KEEP_COLS = ["record_id", "age_approx", "sex", "anatom_site_general"]

# Verified 7-category site mapping (matches Stage 1 metadata branch:
# site_mapping with num_sites = 7, meta_dim = 2 + 7 = 9)
SITE_MAPPING_ORDER = [
    "head/neck", "torso", "upper extremity", "lower extremity",
    "palms/soles", "oral/genital", "unknown",
]
TORSO_VARIANTS = {"anterior torso", "posterior torso", "lateral torso", "torso"}

PROHIBITED_TERMS = [
    # Diagnostic / target-related language
    "malignant", "malignancy", "benign", "melanoma", "cancer", "carcinoma",
    "histology", "histopathology", "biopsy", "breslow", "ulceration",
    "metastasis", "diagnosis", "diagnosed", "suspicious", "risk",
    "likelihood", "prognosis", "excision", "treatment",

    # Unsupported clinical inference
    "symptom", "symptoms",
    "characteristic", "characteristics",
    "origin", "cause", "duration",
    "evaluation", "evaluate", "evaluated",
    "examination", "investigation",
    "care", "management",
    "follow-up", "follow up",
    "warranted",

    # Unsupported life-stage inference
    "infant", "baby", "newborn", "neonate", "neonatal",
    "child", "children", "toddler", "adolescent", "teenager",
    "adult", "elderly", "pediatric", "paediatric",
    "boy", "girl", "man", "woman",
]
PROHIBITED_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in PROHIBITED_TERMS) + r")\b", re.IGNORECASE
)

SYSTEM_PROMPT = """You are generating a short synthetic clinical note from
structured demographic data only.

You will be given exactly three facts:
- age
- sex
- lesion anatomical location

Use ONLY those three facts.
Preserve the supplied age literally as a numeric age in years.
If Age is 0, write "0-year-old"; never replace any numeric age with a life-stage label.

Do not state, imply, infer, or guess:
- diagnosis or malignancy status
- melanoma, cancer, benign or malignant disease
- pathology, histology, biopsy, Breslow thickness or ulceration
- symptoms or lesion characteristics
- lesion origin, cause or duration
- examination or investigation findings
- risk, likelihood or prognosis
- treatment, management, follow-up or care recommendations
- any life-stage description such as infant, child, adolescent, adult or elderly

Write exactly ONE neutral clinical sentence describing the patient's
age, sex and lesion location. Add no other clinical information."""

USER_TEMPLATE = """Age: {age}
Sex: {sex}
Lesion location: {site}

Write exactly one neutral clinical sentence using only these facts."""

# ============================== HELPERS ==============================


def first_present(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns {list(df.columns)}")


def harmonise_site(raw_site) -> str:
    if pd.isna(raw_site) or str(raw_site).strip() == "":
        return "unknown"
    s = str(raw_site).strip().lower()
    if s in TORSO_VARIANTS:
        return "torso"
    if s in SITE_MAPPING_ORDER:
        return s
    return "unknown"


def load_and_standardise(path: str, source_name: str, expected_rows: int) -> pd.DataFrame:
    raw = pd.read_csv(path)
    id_col = first_present(raw, ID_COL_CANDIDATES)
    age_col = first_present(raw, AGE_COL_CANDIDATES)
    sex_col = first_present(raw, SEX_COL_CANDIDATES)
    site_col = first_present(raw, SITE_COL_CANDIDATES)

    # Check for missing IDs BEFORE string conversion — astype(str) would otherwise
    # turn a real NaN into the literal string "nan", silently defeating isna() later.
    raw_missing_id = raw[id_col].isna().sum()
    assert raw_missing_id == 0, f"{source_name}: {raw_missing_id} missing record_id values before conversion"

    out = pd.DataFrame({
        "record_id": raw[id_col].astype(str).str.strip(),
        "age_approx": pd.to_numeric(raw[age_col], errors="coerce"),
        "sex": raw[sex_col].astype(str).str.lower().str.strip(),
        "anatom_site_general": raw[site_col].apply(harmonise_site),
    })
    out["source"] = source_name

    # --- alignment / integrity assertions ---
    assert len(out) == expected_rows, (
        f"{source_name}: expected {expected_rows} rows, got {len(out)}. "
        f"Confirm EXPECTED_*_ROWS matches your official split before proceeding."
    )
    bad_id_strings = out["record_id"].isna() | out["record_id"].isin(["nan", "none", "null", ""])
    assert bad_id_strings.sum() == 0, (
        f"{source_name}: {bad_id_strings.sum()} record_id values are empty/nan-string after conversion"
    )
    dupe_count = out["record_id"].duplicated().sum()
    assert dupe_count == 0, f"{source_name}: {dupe_count} duplicate record_id values found"

    return out


def impute_from_train(train_df, val_df, siim_df):
    age_median = train_df["age_approx"].median()
    assert pd.notna(age_median), "No valid age values found in official training split"

    # Clean the literal "nan" string (introduced by astype(str) upstream) before
    # computing the mode — otherwise "nan" itself can participate as a candidate.
    train_sex_clean = train_df["sex"].replace({"nan": pd.NA, "none": pd.NA, "": pd.NA})
    sex_mode_series = train_sex_clean.mode(dropna=True)
    assert len(sex_mode_series) > 0, "No valid sex values found in official training split"
    sex_mode = sex_mode_series.iloc[0]

    for d in (train_df, val_df, siim_df):
        d["age_approx"] = d["age_approx"].fillna(age_median)   # no rounding — preserve as-is
        d["sex"] = d["sex"].replace({"nan": pd.NA, "none": pd.NA, "": pd.NA}).fillna(sex_mode)
        d["anatom_site_general"] = d["anatom_site_general"].fillna("unknown")  # fixed category, not a training statistic

    return age_median, sex_mode


def build_profile_table(*frames):
    combined = pd.concat(frames, ignore_index=True)

    profile_cols = ["age_approx", "sex", "anatom_site_general"]
    unique_profiles = (
        combined[profile_cols]
        .drop_duplicates()
        .sort_values(profile_cols)          # deterministic ordering across reruns
        .reset_index(drop=True)
    )
    unique_profiles["profile_id"] = unique_profiles.index

    merged = combined.merge(unique_profiles, on=profile_cols, how="left")
    assert merged["profile_id"].isna().sum() == 0, "Some records failed to map to a profile_id"
    return merged, unique_profiles


def format_age_for_prompt(age_value) -> str:
    # Display 60.0 as "60" without mutating the underlying stored value
    if float(age_value).is_integer():
        return str(int(age_value))
    return str(age_value)


def validate_note(note: str) -> bool:
    if note is None:
        return False

    note = note.strip()

    if not note:
        return False

    word_count = len(note.split())

    if word_count < MIN_WORDS or word_count > MAX_WORDS:
        return False

    if PROHIBITED_PATTERN.search(note) is not None:
        return False

    sentence_endings = re.findall(r"[.!?]+", note)
    if len(sentence_endings) != 1:
        return False

    return True


def call_groq_with_backoff(client: Groq, user_msg: str):
    """API-level retry: network errors / rate limits. Distinct from content validation."""
    last_exc = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_TOKENS,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            last_exc = e
            msg = str(e).lower()
            if "429" in msg or "rate limit" in msg:
                print(f"  Rate limited (attempt {attempt}/{MAX_API_RETRIES}), "
                      f"backing off {RATE_LIMIT_BACKOFF_SECONDS}s...")
                time.sleep(RATE_LIMIT_BACKOFF_SECONDS)
            else:
                print(f"  API error (attempt {attempt}/{MAX_API_RETRIES}): {e}")
                time.sleep(REQUEST_DELAY_SECONDS)
    raise RuntimeError(f"Groq API call failed after {MAX_API_RETRIES} attempts: {last_exc}")


def current_config_fingerprint() -> dict:
    return {
        "model": GROQ_MODEL,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "system_prompt": SYSTEM_PROMPT,
        "user_template": USER_TEMPLATE,
    }


def load_checkpoint(path: str) -> dict:
    """Return {profile_id: record_dict} of already-generated, valid profiles.
    Raises if any entry's generation config doesn't match the current config —
    prevents silently mixing notes generated under different settings."""
    done = {}
    current_fp = current_config_fingerprint()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") != "valid":
                    continue
                rec_fp = {
                    "model": rec.get("groq_model"),
                    "temperature": rec.get("temperature"),
                    "top_p": rec.get("top_p"),
                    "max_tokens": rec.get("max_tokens"),
                    "system_prompt": rec.get("system_prompt"),
                    "user_template": rec.get("user_template_used"),
                }
                # user_template_used stores the *template*, not the filled-in prompt,
                # so it can be compared directly against USER_TEMPLATE.
                if rec_fp != current_fp:
                    raise RuntimeError(
                        f"Checkpoint at {path} contains entries generated under a "
                        f"different config (model/temperature/top_p/max_tokens/prompt "
                        f"changed). Either revert CONFIG to match, or delete/rename this "
                        f"checkpoint file to start the full generation fresh under the new "
                        f"config. Refusing to silently mix generations."
                    )
                done[rec["profile_id"]] = rec
    return done


def append_checkpoint(path: str, record: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def generate_all_profiles(client: Groq, unique_profiles: pd.DataFrame,
                           checkpoint_path: str, limit: int | None = None) -> pd.DataFrame:
    already_done = load_checkpoint(checkpoint_path)
    print(f"  Resuming: {len(already_done)} profiles already validated in {checkpoint_path}.")

    records = list(already_done.values())
    remaining = unique_profiles[~unique_profiles["profile_id"].isin(already_done.keys())]
    if limit is not None:
        remaining = remaining.head(limit)
        print(f"  PILOT MODE: generating at most {limit} new profile(s) this run.")

    for _, row in remaining.iterrows():
        age, sex, site, pid = row["age_approx"], row["sex"], row["anatom_site_general"], row["profile_id"]
        user_msg = USER_TEMPLATE.format(age=format_age_for_prompt(age), sex=sex, site=site)

        note, status = None, "failed"
        for attempt in range(1, MAX_CONTENT_RETRIES + 1):
            candidate = call_groq_with_backoff(client, user_msg)
            time.sleep(REQUEST_DELAY_SECONDS)
            if validate_note(candidate):
                note, status = candidate, "valid"
                break
            else:
                note = candidate  # keep last attempt for the review file
                status = f"failed_validation_attempt_{attempt}"

        if status != "valid":
            status = "NEEDS_MANUAL_REVIEW"

        record = {
            "profile_id": int(pid),
            "age": age,
            "sex": sex,
            "site": site,
            "clinical_note": note,
            "status": status,
            "note_length_words": len(note.split()) if note else 0,
            "groq_model": GROQ_MODEL,
            "system_prompt": SYSTEM_PROMPT,
            "user_template_used": USER_TEMPLATE,
            "user_prompt": user_msg,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        append_checkpoint(checkpoint_path, record)   # persist immediately — survives a crash mid-run
        records.append(record)

    return pd.DataFrame(records)


def write_split_output(merged: pd.DataFrame, notes_by_profile: pd.DataFrame, source_name: str, filename: str):
    split_df = merged[merged["source"] == source_name].copy()
    out = split_df.merge(
        notes_by_profile[["profile_id", "clinical_note", "status", "note_length_words"]],
        on="profile_id", how="left",
    )
    out = out[["record_id", "profile_id", "age_approx", "sex", "anatom_site_general",
               "clinical_note", "status", "note_length_words"]]
    out = out.rename(columns={"age_approx": "age", "anatom_site_general": "site"})

    assert out["clinical_note"].isna().sum() == 0, f"{source_name}: null clinical_note present"
    assert (out["status"] != "valid").sum() == 0, f"{source_name}: non-valid status present in final output"

    out_path = os.path.join(OUT_DIR, filename)
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows -> {out_path}")
    return out


# ============================== MAIN ==============================


def prepare_data():
    """Steps 1-3 of the checklist: load, impute, build profile table. No Groq calls."""
    print("Loading and standardising metadata sources...")
    train_df = load_and_standardise(TRAIN_METADATA_PATH, "train", EXPECTED_TRAIN_ROWS)
    val_df = load_and_standardise(VAL_METADATA_PATH, "val", EXPECTED_VAL_ROWS)
    siim_df = load_and_standardise(SIIM_METADATA_PATH, "siim", EXPECTED_SIIM_ROWS)
    print(f"  Row counts OK: train={len(train_df)}, val={len(val_df)}, siim={len(siim_df)}")

    for d in (train_df, val_df, siim_df):
        actual_cols = set(d.columns) - {"source"}
        assert actual_cols == set(KEEP_COLS), (
            f"Unexpected columns reached the prompt-building frame: {actual_cols - set(KEEP_COLS)}"
        )
    print("  Column whitelist OK: only", KEEP_COLS)

    print("Imputing from training statistics only...")
    age_median, sex_mode = impute_from_train(train_df, val_df, siim_df)
    print(f"  train age median = {age_median}, train sex mode = {sex_mode}")
    for name, d in [("train", train_df), ("val", val_df), ("siim", siim_df)]:
        assert d["age_approx"].isna().sum() == 0, f"{name}: age nulls remain after imputation"
        assert d["sex"].isna().sum() == 0, f"{name}: sex nulls remain after imputation"
        assert d["anatom_site_general"].isna().sum() == 0, f"{name}: site nulls remain after imputation"
    print("  No remaining nulls in age/sex/site across all three splits.")

    print("Building deterministic unique profile table...")
    merged, unique_profiles = build_profile_table(train_df, val_df, siim_df)
    print(f"  {len(unique_profiles)} unique profiles across "
          f"{merged.shape[0]} total records "
          f"(train={train_df.shape[0]}, val={val_df.shape[0]}, siim={siim_df.shape[0]})")
    if len(unique_profiles) != 215:
        print(f"  NOTE: expected ~215 profiles per prior audit, got {len(unique_profiles)}. "
              f"Confirm this is expected before proceeding to generation.")
    return merged, unique_profiles


def run_dry_run():
    """Mode: --mode dry-run. Data prep + assertions only, no Groq calls, no .env needed."""
    merged, unique_profiles = prepare_data()
    preview_path = os.path.join(OUT_DIR, "unique_profiles_preview.csv")
    unique_profiles.to_csv(preview_path, index=False)
    print(f"\nDry run complete. No Groq calls made.")
    print(f"Profile table preview written to {preview_path} — eyeball it before spending API calls.")


def run_pilot(n: int):
    """Mode: --mode pilot --n 10. Generates notes for a handful of profiles only, no CSV output.
    Uses a SEPARATE checkpoint from the full run, so pilot notes generated while you're
    still tuning the prompt/temperature can never leak into the final dataset."""
    load_dotenv(Path(ENV_PATH))
    assert os.environ.get("GROQ_API_KEY"), f"GROQ_API_KEY not found after loading {ENV_PATH}"
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    merged, unique_profiles = prepare_data()
    print(f"\nRunning pilot generation for {n} profile(s) at temperature={TEMPERATURE}...")
    print(f"(pilot checkpoint: {PILOT_CHECKPOINT_PATH} — separate from the final checkpoint)")
    notes_by_profile = generate_all_profiles(client, unique_profiles, PILOT_CHECKPOINT_PATH, limit=n)

    print("\n--- PILOT OUTPUT (inspect manually before freezing temperature) ---")
    for _, row in notes_by_profile.iterrows():
        print(f"[{row['status']}] age={row['age']} sex={row['sex']} site={row['site']}")
        print(f"  -> {row['clinical_note']}\n")
    print("Pilot notes are saved to the PILOT checkpoint only. Once you freeze settings, "
          "delete/archive the pilot checkpoint and run --mode full, which uses its own "
          "checkpoint and will generate all profiles fresh under the frozen config.")


def run_full():
    """Mode: --mode full. Generates all remaining profiles, then writes final CSVs if clean."""
    load_dotenv(Path(ENV_PATH))
    assert os.environ.get("GROQ_API_KEY"), f"GROQ_API_KEY not found after loading {ENV_PATH}"
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    merged, unique_profiles = prepare_data()
    print("\nGenerating notes via Groq (checkpointed, one call per profile)...")
    notes_by_profile = generate_all_profiles(client, unique_profiles, CHECKPOINT_PATH)

    needs_review = notes_by_profile[notes_by_profile["status"] != "valid"]
    if len(needs_review):
        review_path = os.path.join(OUT_DIR, "profiles_needing_manual_review.csv")
        needs_review.to_csv(review_path, index=False)
        print(f"\nSTOPPED: {len(needs_review)} profile(s) failed automated validation "
              f"after {MAX_CONTENT_RETRIES} attempts.")
        print(f"See {review_path}. Do NOT hand-edit these notes and mark them valid — that "
              f"would mix human-authored text into a dataset meant to be purely Groq-generated.\n"
              f"If this was a transient API/network error (config unchanged): just rerun "
              f"--mode full — it resumes from checkpoint and retries only the still-failing "
              f"profiles.\n"
              f"If you need to change the prompt/model/temperature/top_p/max_tokens because "
              f"the model keeps producing bad notes for some profiles: archive or delete "
              f"{CHECKPOINT_PATH}, update CONFIG, and rerun --mode full from scratch. The "
              f"fingerprint guard will refuse to resume a checkpoint against a different "
              f"config, so a partial checkpoint under the old settings cannot be mixed with "
              f"notes generated under the new ones. Final CSVs are only written once every "
              f"profile is 'valid' under one single frozen configuration.")
        return  # hard gate

    print("All profiles valid. Writing per-split output CSVs (no target column)...")
    write_split_output(merged, notes_by_profile, "train", "stage2_corrected_train_notes.csv")
    write_split_output(merged, notes_by_profile, "val", "stage2_corrected_val_notes.csv")
    write_split_output(merged, notes_by_profile, "siim", "stage2_corrected_siim_notes.csv")

    profiles_path = os.path.join(OUT_DIR, "unique_profiles_final.csv")
    unique_profiles.to_csv(profiles_path, index=False)
    print(f"Wrote final frozen profile table -> {profiles_path} "
          f"(audit trail: age/sex/site -> profile_id -> note)")

    print("Done. Run the full QA checklist in the plan doc before locking Section 3.6.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corrected Stage 2 synthetic note generation")
    parser.add_argument("--mode", choices=["dry-run", "pilot", "full"], required=True,
                         help="dry-run: data prep + counts/profile check only, no Groq calls. "
                              "pilot: generate N notes to inspect before freezing settings. "
                              "full: generate everything and write final CSVs (hard-gated on zero failures).")
    parser.add_argument("--n", type=int, default=10, help="Number of profiles to generate in pilot mode.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="ISIC-DICM-17K directory containing train-set-metadata.csv and valid-set-metadata.csv.",
    )
    parser.add_argument(
        "--siim-dir",
        type=Path,
        default=DEFAULT_SIIM_DIR,
        help="SIIM-ISIC 2020 directory containing test.csv.",
    )
    parser.add_argument(
        "--env-path",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help="Path to .env containing GROQ_API_KEY. Not required for --mode dry-run.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for corrected Stage 2 outputs and checkpoints.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    siim_dir = args.siim_dir.expanduser().resolve()

    TRAIN_METADATA_PATH = data_dir / "train-set-metadata.csv"
    VAL_METADATA_PATH = data_dir / "valid-set-metadata.csv"
    SIIM_METADATA_PATH = siim_dir / "test.csv"
    ENV_PATH = args.env_path.expanduser().resolve()

    OUT_DIR = args.out_dir.expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PILOT_CHECKPOINT_PATH = OUT_DIR / "stage2_pilot_checkpoint.jsonl"
    CHECKPOINT_PATH = OUT_DIR / "stage2_generation_checkpoint.jsonl"

    if args.mode == "dry-run":
        run_dry_run()
    elif args.mode == "pilot":
        run_pilot(args.n)
    elif args.mode == "full":
        run_full()