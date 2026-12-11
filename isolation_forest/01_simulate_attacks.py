"""
=============================================================
Attack Simulation for flaws.cloud Dataset
=============================================================
Injects synthetic attack rows into the clean dataset so you
have labelled data to test the Isolation Forest.

Attack scenarios mapped to real flaws.cloud vulnerabilities:
  1. S3 Public Bucket Enumeration    (flaws.cloud challenge 1)
  2. Credential Exfiltration via EC2 Metadata (challenge 2)
  3. Cross-Account Role Assumption   (challenge 3)
  4. CloudTrail Disabling / Log Tampering
  5. Rapid API Scanning (Port-scanner equivalent)
  6. Privilege Escalation (IAM PassRole abuse)

Output: augmented CSV with a 'label' column
  1  = normal
 -1  = attack / anomaly
=============================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import uuid, random, string

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def random_ip(private=False):
    if private:
        return f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
    return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"

def random_event_id():
    return str(uuid.uuid4()).replace("-", "")[:16].upper()

def random_request_id():
    return str(uuid.uuid4())

def ts(base: datetime, offset_minutes: float = 0) -> str:
    t = base + timedelta(minutes=offset_minutes)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


# ─────────────────────────────────────────────
# ATTACK 1: S3 Bucket Enumeration / Public ACL Reads
# Mirrors flaws.cloud challenge 1 – public bucket discovery
# ─────────────────────────────────────────────
def simulate_s3_enumeration(n_events: int = 60,
                             base_time: datetime = None) -> pd.DataFrame:
    """
    Attacker probes many S3 buckets rapidly from a single IP.
    Anomaly signals:
      - ip_event_count >> normal
      - ip_unique_event_types high
      - ip_error_ratio high (many NoSuchBucket / AccessDenied)
      - rapid event_delta_sec
    """
    base = base_time or datetime(2016, 6, 20, 2, 0, 0, tzinfo=timezone.utc)
    attacker_ip = "185.234.219.66"   # plausible external scanner

    bucket_names = [f"flaws{i}" for i in range(n_events)]
    rows = []
    for i, bucket in enumerate(bucket_names):
        # Mix of hits and misses
        error = None if i % 10 == 0 else random.choice(
            ["AccessDenied", "NoSuchBucket", "NoSuchBucket"])
        rows.append({
            "eventID"                        : random_event_id(),
            "eventTime"                      : ts(base, offset_minutes=i * 0.2),  # burst
            "sourceIPAddress"                : attacker_ip,
            "userAgent"                      : "aws-cli/1.10.56 Python/2.7.10",
            "eventName"                      : random.choice(["GetBucketAcl",
                                                              "ListBucket",
                                                              "GetBucketPolicy"]),
            "eventSource"                    : "s3.amazonaws.com",
            "awsRegion"                      : "us-east-1",
            "eventVersion"                   : "1.05",
            "userIdentitytype"               : "AWSAccount",   # anonymous
            "eventType"                      : "AwsApiCall",
            "requestID"                      : random_request_id(),
            "userIdentityaccountId"          : "",
            "userIdentityprincipalId"        : "",
            "userIdentityarn"                : "",
            "userIdentityaccessKeyId"        : "",
            "userIdentityuserName"           : None,
            "errorCode"                      : error,
            "errorMessage"                   : f"Access Denied" if error == "AccessDenied" else None,
            "requestParametersinstanceType"  : None,
            "label"                          : -1,
            "attack_type"                    : "S3_ENUMERATION",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# ATTACK 2: EC2 Metadata Credential Theft
# Mirrors flaws.cloud challenge 2 – SSRF via EC2 metadata
# ─────────────────────────────────────────────
def simulate_credential_theft(base_time: datetime = None) -> pd.DataFrame:
    """
    After stealing EC2 role credentials, attacker calls STS
    then immediately makes IAM / data-plane calls.
    Signals:
      - new accessKeyId never seen before
      - STS GetCallerIdentity → IAM List* → S3 data ops in rapid succession
      - Off-hours timestamp
    """
    base = base_time or datetime(2016, 6, 21, 3, 15, 0, tzinfo=timezone.utc)
    stolen_key = "ASIA" + "".join(random.choices(string.ascii_uppercase, k=16))
    attacker_ip = random_ip()

    sequence = [
        ("sts.amazonaws.com",  "GetCallerIdentity",     None),
        ("iam.amazonaws.com",  "ListRoles",             None),
        ("iam.amazonaws.com",  "ListUsers",             None),
        ("iam.amazonaws.com",  "ListAttachedRolePolicies", None),
        ("s3.amazonaws.com",   "ListBuckets",           None),
        ("s3.amazonaws.com",   "GetObject",             None),
        ("s3.amazonaws.com",   "GetObject",             None),
    ]

    rows = []
    for i, (source, event, itype) in enumerate(sequence):
        rows.append({
            "eventID"                        : random_event_id(),
            "eventTime"                      : ts(base, offset_minutes=i * 0.5),
            "sourceIPAddress"                : attacker_ip,
            "userAgent"                      : "Boto3/1.4.4 Python/3.6.1 botocore/1.5.75",
            "eventName"                      : event,
            "eventSource"                    : source,
            "awsRegion"                      : "us-east-1",
            "eventVersion"                   : "1.05",
            "userIdentitytype"               : "AssumedRole",
            "eventType"                      : "AwsApiCall",
            "requestID"                      : random_request_id(),
            "userIdentityaccountId"          : "975426262029",
            "userIdentityprincipalId"        : f"AROA:i-{random.randint(100000,999999)}",
            "userIdentityarn"                : "arn:aws:sts::975426262029:assumed-role/ec2-role/stolen",
            "userIdentityaccessKeyId"        : stolen_key,
            "userIdentityuserName"           : None,
            "errorCode"                      : None,
            "errorMessage"                   : None,
            "requestParametersinstanceType"  : itype,
            "label"                          : -1,
            "attack_type"                    : "CREDENTIAL_THEFT",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# ATTACK 3: Cross-Account Role Assumption
# Mirrors flaws.cloud challenge 3
# ─────────────────────────────────────────────
def simulate_cross_account_attack(base_time: datetime = None) -> pd.DataFrame:
    """
    Attacker assumes a role in a target account, then exfiltrates data.
    Signals:
      - user_unique_ips high (external IP assuming internal role)
      - AssumeRole from external IP
      - Cross-account ARN pattern
    """
    base = base_time or datetime(2016, 6, 22, 14, 0, 0, tzinfo=timezone.utc)
    attacker_ip = random_ip()
    target_account = "975426262029"

    events = [
        ("sts.amazonaws.com", "AssumeRole"),
        ("iam.amazonaws.com", "GetAccountAuthorizationDetails"),
        ("s3.amazonaws.com",  "ListBuckets"),
        ("s3.amazonaws.com",  "GetBucketAcl"),
        ("s3.amazonaws.com",  "GetObject"),
        ("s3.amazonaws.com",  "GetObject"),
        ("cloudtrail.amazonaws.com", "DescribeTrails"),
    ]

    rows = []
    for i, (source, event) in enumerate(events):
        rows.append({
            "eventID"                        : random_event_id(),
            "eventTime"                      : ts(base, offset_minutes=i),
            "sourceIPAddress"                : attacker_ip,
            "userAgent"                      : "aws-sdk-java/1.11.106",
            "eventName"                      : event,
            "eventSource"                    : source,
            "awsRegion"                      : "us-west-2",
            "eventVersion"                   : "1.05",
            "userIdentitytype"               : "AssumedRole",
            "eventType"                      : "AwsApiCall",
            "requestID"                      : random_request_id(),
            "userIdentityaccountId"          : "888888888888",   # attacker's account
            "userIdentityprincipalId"        : "AROA:session-1",
            "userIdentityarn"                : f"arn:aws:sts::{target_account}:assumed-role/target-role/hacked",
            "userIdentityaccessKeyId"        : "ASIA" + "".join(random.choices(string.ascii_uppercase, k=16)),
            "userIdentityuserName"           : None,
            "errorCode"                      : None,
            "errorMessage"                   : None,
            "requestParametersinstanceType"  : None,
            "label"                          : -1,
            "attack_type"                    : "CROSS_ACCOUNT",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# ATTACK 4: CloudTrail Tampering
# Attacker tries to disable logging to evade detection
# ─────────────────────────────────────────────
def simulate_cloudtrail_disable(base_time: datetime = None) -> pd.DataFrame:
    """
    Rare & high-severity: StopLogging, DeleteTrail.
    IF should score this as extreme outlier (never in training).
    """
    base = base_time or datetime(2016, 6, 23, 1, 0, 0, tzinfo=timezone.utc)
    attacker_ip = random_ip()

    events = [
        "DescribeTrails",
        "GetTrailStatus",
        "StopLogging",       # ← critical
        "DeleteTrail",       # ← critical
    ]

    rows = []
    for i, event in enumerate(events):
        rows.append({
            "eventID"                        : random_event_id(),
            "eventTime"                      : ts(base, offset_minutes=i * 2),
            "sourceIPAddress"                : attacker_ip,
            "userAgent"                      : "aws-cli/1.11.44",
            "eventName"                      : event,
            "eventSource"                    : "cloudtrail.amazonaws.com",
            "awsRegion"                      : "us-east-1",
            "eventVersion"                   : "1.05",
            "userIdentitytype"               : "IAMUser",
            "eventType"                      : "AwsApiCall",
            "requestID"                      : random_request_id(),
            "userIdentityaccountId"          : "975426262029",
            "userIdentityprincipalId"        : "AIDA:attacker-user",
            "userIdentityarn"                : "arn:aws:iam::975426262029:user/attacker",
            "userIdentityaccessKeyId"        : "AKIA" + "".join(random.choices(string.ascii_uppercase, k=16)),
            "userIdentityuserName"           : "attacker",
            "errorCode"                      : None,
            "errorMessage"                   : None,
            "requestParametersinstanceType"  : None,
            "label"                          : -1,
            "attack_type"                    : "CLOUDTRAIL_TAMPER",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# ATTACK 5: API Scanning / Brute Force
# ─────────────────────────────────────────────
def simulate_api_scanning(n_events: int = 80,
                           base_time: datetime = None) -> pd.DataFrame:
    """
    Attacker systematically calls every Describe/List API.
    Signals:
      - ip_unique_event_types very high
      - event_delta_sec very small (automated)
      - ip_error_ratio moderate
    """
    base = base_time or datetime(2016, 6, 24, 4, 0, 0, tzinfo=timezone.utc)
    attacker_ip = random_ip()

    scan_events = [
        ("ec2.amazonaws.com",          "DescribeInstances"),
        ("ec2.amazonaws.com",          "DescribeSecurityGroups"),
        ("ec2.amazonaws.com",          "DescribeVpcs"),
        ("ec2.amazonaws.com",          "DescribeSubnets"),
        ("rds.amazonaws.com",          "DescribeDBInstances"),
        ("lambda.amazonaws.com",       "ListFunctions"),
        ("iam.amazonaws.com",          "ListUsers"),
        ("iam.amazonaws.com",          "ListRoles"),
        ("iam.amazonaws.com",          "ListPolicies"),
        ("s3.amazonaws.com",           "ListBuckets"),
        ("cloudformation.amazonaws.com","DescribeStacks"),
        ("secretsmanager.amazonaws.com","ListSecrets"),
        ("kms.amazonaws.com",          "ListKeys"),
        ("elasticloadbalancing.amazonaws.com", "DescribeLoadBalancers"),
        ("autoscaling.amazonaws.com",  "DescribeAutoScalingGroups"),
    ]

    rows = []
    for i in range(n_events):
        source, event = random.choice(scan_events)
        error = "AccessDenied" if random.random() < 0.3 else None
        rows.append({
            "eventID"                        : random_event_id(),
            "eventTime"                      : ts(base, offset_minutes=i * 0.05),  # very rapid
            "sourceIPAddress"                : attacker_ip,
            "userAgent"                      : "ScoutSuite/5.9.0 Python/3.8",
            "eventName"                      : event,
            "eventSource"                    : source,
            "awsRegion"                      : random.choice(["us-east-1", "us-west-2", "eu-west-1"]),
            "eventVersion"                   : "1.05",
            "userIdentitytype"               : "IAMUser",
            "eventType"                      : "AwsApiCall",
            "requestID"                      : random_request_id(),
            "userIdentityaccountId"          : "975426262029",
            "userIdentityprincipalId"        : "AIDA:scanner",
            "userIdentityarn"                : "arn:aws:iam::975426262029:user/scanner",
            "userIdentityaccessKeyId"        : "AKIA" + "".join(random.choices(string.ascii_uppercase, k=16)),
            "userIdentityuserName"           : "scanner",
            "errorCode"                      : error,
            "errorMessage"                   : None,
            "requestParametersinstanceType"  : None,
            "label"                          : -1,
            "attack_type"                    : "API_SCANNING",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# ATTACK 6: Privilege Escalation (IAM PassRole)
# ─────────────────────────────────────────────
def simulate_privilege_escalation(base_time: datetime = None) -> pd.DataFrame:
    """
    Classic IAM privilege escalation: user with PassRole creates a new
    Lambda function with an admin role, then invokes it.
    Signals:
      - eventName sequence: PassRole → CreateFunction → InvokeFunction
      - userIdentitytype switches from IAMUser → Lambda
    """
    base = base_time or datetime(2016, 6, 25, 11, 0, 0, tzinfo=timezone.utc)
    attacker_ip = random_ip()

    events = [
        ("iam.amazonaws.com",    "GetUser",            "IAMUser"),
        ("iam.amazonaws.com",    "ListAttachedUserPolicies", "IAMUser"),
        ("iam.amazonaws.com",    "PassRole",           "IAMUser"),
        ("lambda.amazonaws.com", "CreateFunction",     "IAMUser"),
        ("lambda.amazonaws.com", "InvokeFunction",     "IAMUser"),
        ("iam.amazonaws.com",    "AttachUserPolicy",   "AssumedRole"),   # escalated!
        ("iam.amazonaws.com",    "CreateUser",         "AssumedRole"),
        ("iam.amazonaws.com",    "CreateAccessKey",    "AssumedRole"),
    ]

    rows = []
    for i, (source, event, identity_type) in enumerate(events):
        rows.append({
            "eventID"                        : random_event_id(),
            "eventTime"                      : ts(base, offset_minutes=i * 1.5),
            "sourceIPAddress"                : attacker_ip,
            "userAgent"                      : "aws-cli/2.0.0",
            "eventName"                      : event,
            "eventSource"                    : source,
            "awsRegion"                      : "us-east-1",
            "eventVersion"                   : "1.05",
            "userIdentitytype"               : identity_type,
            "eventType"                      : "AwsApiCall",
            "requestID"                      : random_request_id(),
            "userIdentityaccountId"          : "975426262029",
            "userIdentityprincipalId"        : "AIDA:low-priv-user",
            "userIdentityarn"                : "arn:aws:iam::975426262029:user/low-priv",
            "userIdentityaccessKeyId"        : "AKIA" + "".join(random.choices(string.ascii_uppercase, k=16)),
            "userIdentityuserName"           : "low-priv",
            "errorCode"                      : None,
            "errorMessage"                   : None,
            "requestParametersinstanceType"  : None,
            "label"                          : -1,
            "attack_type"                    : "PRIV_ESCALATION",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# COMBINE, FEATURE-ENGINEER & EXPORT
# ─────────────────────────────────────────────
def inject_attacks(clean_csv: str,
                   output_csv: str = "flaws_cloud_augmented.csv",
                   attack_fraction: float = 0.05,
                   normal_cap: int = 5000) -> pd.DataFrame:
    """
    1. Load original flaws.cloud CSV and undersample normal rows to normal_cap.
    2. Synthesise attack rows for all 6 scenarios and scale to attack_fraction.
    3. Save the RAW augmented CSV (all original columns + label + attack_type).
    4. Run the full feature-engineering pipeline from 01_data_preparation.py
       on the combined data so that IP/user aggregates are computed across
       the whole dataset (normal + attack rows together).
    5. Save the PREPARED CSV (raw columns + all engineered features) to
       <stem>_prepared.csv — this is what 02 and 04 should load.

    WHY undersample:
      The raw dataset has ~1.9M normal rows vs ~166 synthetic attack rows
      (0.009% attack rate). At that ratio:
        - contamination in IF cannot be set correctly
        - Avg Precision collapses to ~0.001
        - Low-volume attacks (CLOUDTRAIL_TAMPER, CREDENTIAL_THEFT) score
          near the normal boundary and are missed
      Capping normals at 5 000 gives a clean ~5% attack ratio that matches
      the contamination parameter, making the problem learnable.

    Args:
        clean_csv       : path to original flaws.cloud CSV
        output_csv      : path for raw augmented CSV output
        attack_fraction : target proportion of attacks in final dataset (default 0.05)
        normal_cap      : max normal rows to keep (default 5 000; None = keep all)
    """
    # ── Import pipeline from script 01 ──
    from data_preparation import prepare_data, save_prepared_data  # rename if needed

    # ── Step 1: load and undersample normal rows ──
    df_clean = pd.read_csv(clean_csv)
    n_original = len(df_clean)

    if normal_cap and len(df_clean) > normal_cap:
        df_clean = df_clean.sample(normal_cap, random_state=42)
        print(f"[*] Undersampled normal rows: {n_original:,} → {len(df_clean):,}")

    df_clean["label"]       = 1
    df_clean["attack_type"] = "NORMAL"

    # ── Step 2: synthesise attacks ──
    base = datetime(2016, 6, 20, 0, 0, 0, tzinfo=timezone.utc)
    attack_dfs = [
        simulate_s3_enumeration(n_events=60, base_time=base),
        simulate_credential_theft(base_time=base + timedelta(days=1)),
        simulate_cross_account_attack(base_time=base + timedelta(days=2)),
        simulate_cloudtrail_disable(base_time=base + timedelta(days=3)),
        simulate_api_scanning(n_events=80, base_time=base + timedelta(days=4)),
        simulate_privilege_escalation(base_time=base + timedelta(days=5)),
    ]

    df_attacks = pd.concat(attack_dfs, ignore_index=True)

    # Scale attacks to hit the desired fraction against the (capped) normal set.
    # Always keep at least one copy of every attack scenario.
    n_normal = len(df_clean)
    target_attacks = max(
        len(df_attacks),   # never drop below the natural scenario count
        int(n_normal * attack_fraction / (1 - attack_fraction))
    )
    if len(df_attacks) < target_attacks:
        # Oversample by repeating rows (each repetition is a plausible
        # second wave of the same attack pattern)
        repeats = (target_attacks // len(df_attacks)) + 1
        df_attacks = pd.concat([df_attacks] * repeats, ignore_index=True)
        df_attacks = df_attacks.sample(target_attacks, random_state=42)

    actual_frac = len(df_attacks) / (n_normal + len(df_attacks))
    print(f"[*] Dataset balance → normal: {n_normal:,}  attacks: {len(df_attacks):,}"
          f"  ({100*actual_frac:.1f}% attack rate)")

    df_augmented = (pd.concat([df_clean, df_attacks], ignore_index=True)
                      .sample(frac=1, random_state=42)
                      .reset_index(drop=True))

    # Save raw augmented CSV (preserves original column schema)
    df_augmented.to_csv(output_csv, index=False)
    print(f"\n[✓] Raw augmented CSV saved → {output_csv}")
    print(f"    Normal rows  : {(df_augmented['label'] == 1).sum():,}")
    print(f"    Attack rows  : {(df_augmented['label'] == -1).sum():,}")
    print(f"    Attack types :\n{df_augmented[df_augmented['label']==-1]['attack_type'].value_counts().to_string()}")

    # ── Step 3: run feature engineering on the combined dataset ──
    # This is critical: IP/user aggregate features must be computed
    # across ALL rows (normal + attack) so that attack IPs get their
    # correct ip_event_count, ip_error_ratio, etc.
    print(f"\n[*] Running feature engineering pipeline on augmented data …")
    result = prepare_data(output_csv)

    # Carry label and attack_type through into the prepared DataFrame
    prepared_df = result["df"]
    if "label" not in prepared_df.columns:
        prepared_df["label"]       = df_augmented["label"].values
        prepared_df["attack_type"] = df_augmented["attack_type"].values

    result["df"] = prepared_df

    # ── Step 4: save the prepared (feature-engineered) CSV ──
    stem = output_csv.replace(".csv", "")
    prepared_csv = f"{stem}_prepared.csv"
    save_prepared_data(result, prepared_csv)

    print(f"\n[✓] Use '{prepared_csv}' as input to 02_train_isolation_forest.py and 04_test_evaluate.py")
    return prepared_df


# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    clean_csv    = sys.argv[1] if len(sys.argv) > 1 else "flaws_cloud.csv"
    output_csv   = sys.argv[2] if len(sys.argv) > 2 else "flaws_cloud_augmented.csv"
    normal_cap   = int(sys.argv[4]) if len(sys.argv) > 3 else 5000
    atk_fraction = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05

    df = inject_attacks(clean_csv, output_csv,
                        attack_fraction=atk_fraction,
                        normal_cap=normal_cap)
    print("\nSample of flagged attack rows:")
    cols = ["eventTime", "eventName", "sourceIPAddress",
            "ip_event_count", "ip_error_ratio", "event_delta_sec",
            "label", "attack_type"]
    present = [c for c in cols if c in df.columns]
    print(df[df["label"] == -1][present].head(10).to_string(index=False))
