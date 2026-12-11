/*
 * synthetic_dataset_generator_v4.cpp
 *
 * Generates synthetic CloudTrail data in TWO output formats that exactly mirror
 * the two write paths in zta-telemetry-processor:
 *
 *   PATH A → synthetic_s3_training.json
 *     Mirrors what the processor writes to S3 (the training data source).
 *     Core fields: event_id, event_time, event_name, user_id, source_ip,
 *                  error_code, user_agent, label
 *     ADDED (v4): Pre-computed feature columns so generate_lstm_training_data.py
 *                 can build the (50, 8) input matrix directly without re-deriving.
 *       - time_delta_log : log1p(seconds since previous event for this user), 0 for first
 *       - hour_sin       : sin(2π·hour/24)
 *       - hour_cos       : cos(2π·hour/24)
 *       - is_weekend     : 1 if Saturday or Sunday, else 0
 *       - is_privileged  : 1 if action is in the PRIVILEGED set, else 0
 *       - action_freq    : fraction of times this action appears in user's
 *                          current 50-event window (rolling, computed per-user
 *                          over the full sorted event list at write time)
 *     Note: action_id is NOT stored here — it is derived by LabelEncoder at
 *           preprocessing time (fit on train split only, 0 = <UNK>).
 *
 *   PATH B → synthetic_dynamodb.json
 *     Mirrors the DynamoDB UserBehaviourProfiles table structure.
 *     Per-user records with recent_events list: [{a, t, e}]
 *     - a: eventName string (NOT an integer ID)
 *     - t: ISO 8601 string "YYYY-MM-DDTHH:MM:SSZ"  (NOT Unix epoch)
 *     - e: raw errorCode string OR "0"              (NOT binary int)
 *     UNCHANGED from v3 — the Lambda scorer derives all 8 features at runtime
 *     from {a, t, e} using build_feature_matrix().
 *
 * Changes from v3:
 *  1. S3 training output includes 6 pre-computed feature fields per event:
 *       time_delta_log, hour_sin, hour_cos, is_weekend, is_privileged, action_freq
 *     These are computed over the per-user sorted event list so they match
 *     exactly what build_feature_matrix() would compute at inference time.
 *     Training-serving skew is eliminated because both paths use the same logic.
 *
 *  2. action_freq is computed using a sliding 50-event window over the user's
 *     full event history (same window size as EVENTS_PER_SEQ / MAX_SEQ_LEN).
 *     For event i: freq = count(action in events[max(0,i-49)..i]) / window_len
 *
 *  3. time_delta_log uses log1p(delta_seconds) — handles delta=0 gracefully.
 *     delta is 0 for the first event of each user (no previous event).
 *     Computed from consecutive ISO 8601 timestamps (lexicographic sort is safe
 *     because format is fixed-width).
 *
 *  4. PRIVILEGED set is now a global constant shared between error sampling and
 *     the is_privileged feature — single source of truth.
 *
 * Preprocessing contract (generate_lstm_training_data.py):
 *   READ FROM:   synthetic_s3_training.json  (Path A)
 *   GROUP BY:    user_id (full ARN)
 *   SORT BY:     event_time (ISO 8601 — lexicographic sort is safe)
 *   FEATURES:    [action_id, time_delta_log, error_flag, hour_sin, hour_cos,
 *                 is_weekend, is_privileged, action_freq]   shape (50, 8)
 *   action_id:   LabelEncoder fit on train split only; reserve index 0 for <UNK>
 *   error_flag:  0 if error_code in ('none', '0', None) else 1
 *   WINDOW:      size=50, stride=1
 *   LABEL:       1 if any event in window has label==1
 *   SPLIT:       70/15/15 time-ordered, never shuffle
 *
 * build_feature_matrix() in the LSTM scorer Lambda uses the same derivation
 * from {a, t, e} — guaranteed no training-serving skew.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <map>
#include <ctime>
#include <cmath>
#include <set>
using namespace std;

// ================= CONFIG =================
const int    NUM_USERS      = 100;
const int    SEQ_PER_USER   = 20;
const int    EVENTS_PER_SEQ = 50;
const double ANOMALY_RATIO  = 0.05;
const int    MAX_SEQ_LEN    = 50;   // DynamoDB cap — mirrors processor constant
const string ACCOUNT_ID     = "423517870768"; // Your real AWS account ID

// Base time: 2026-03-01T00:00:00Z (30-day window ending ~2026-03-31)
// 2026-03-01 00:00:00 UTC = 1740787200
const long BASE_EPOCH = 1740787200L;
const int  NUM_DAYS   = 30;

// ================= AWS CloudTrail errorCode strings =================
// Exact strings that appear in real CloudTrail — NOT binary ints.
// Preprocessing: if error_code in ('none', '0', None) → flag=0, else flag=1
vector<string> ERROR_CODES = {
    "AccessDenied",
    "NoSuchEntityException",
    "InvalidParameterException",
    "ResourceNotFoundException",
    "ThrottlingException",
    "UnauthorizedOperation",
};

// ================= User agents =================
vector<string> USER_AGENTS = {
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36",
    "aws-cli/2.15.0 Python/3.11.6 Linux/6.1.0 botocore/2.0.0",
    "aws-cli/2.13.1 Python/3.10.12 Darwin/23.1.0 botocore/1.31.1",
    "Boto3/1.34.0 Python/3.11.0 Linux/5.15.0",
    "console.amazonaws.com",
    "aws-sdk-java/1.12.600",
    "[S3Console/0.4]",
};

// ================= Source IPs =================
vector<string> SOURCE_IPS = {
    "210.212.183.61",
    "103.21.244.0",
    "49.207.192.1",
    "122.170.0.1",
    "157.40.0.1",
    "182.68.0.1",
    "14.139.0.1",
    "59.144.0.1",
};

// ================= ACTION VOCABULARY =================
// Real CloudTrail eventName strings for IAMUser identities only.
vector<string> ACTIONS = {
    // S3
    "ListBuckets",              // 0
    "GetObject",                // 1
    "PutObject",                // 2
    "DeleteObject",             // 3
    "DeleteBucket",             // 4
    "CreateBucket",             // 5
    "HeadObject",               // 6

    // IAM
    "ListUsers",                // 7
    "GetUser",                  // 8
    "CreateUser",               // 9
    "DeleteUser",               // 10
    "AttachUserPolicy",         // 11
    "DetachUserPolicy",         // 12
    "CreateAccessKey",          // 13  — critical: credential theft outcome
    "GetRolePolicy",            // 14
    "PutRolePolicy",            // 15  — critical: privilege escalation
    "ListRoles",                // 16
    "GetAccountPasswordPolicy", // 17
    "GetAccountSummary",        // 18

    // STS
    "GetCallerIdentity",        // 19
    "AssumeRole",               // 20

    // EC2
    "DescribeInstances",        // 21
    "DescribeSecurityGroups",   // 22
    "StartInstances",           // 23
    "StopInstances",            // 24

    // Lambda
    "InvokeFunction",           // 25
    "ListFunctions",            // 26
    "GetFunction",              // 27

    // CloudTrail / audit
    "LookupEvents",             // 28
    "DescribeTrails",           // 29

    // Console
    "ConsoleLogin",             // 30
};
const int N_ACTIONS = (int)ACTIONS.size(); // 31

// ================= PRIVILEGED ACTIONS =================
// Single source of truth — used for BOTH error rate elevation AND is_privileged feature.
// Matches L1 Isolation Forest F5 definition in design doc.
// Must stay in sync with build_feature_matrix() in the LSTM scorer Lambda.
const set<string> PRIVILEGED_SET = {
    "CreateAccessKey",      // credential theft outcome
    "PutRolePolicy",        // privilege escalation
    "AssumeRole",           // lateral movement
    "AttachUserPolicy",     // privilege escalation
    "DetachUserPolicy",     // privilege removal
    "DeleteUser",           // destructive IAM
    "CreateUser",           // IAM write
    "DeleteBucket",         // destructive S3
    "CreateBucket",         // S3 write
    "StartInstances",       // EC2 write
    "StopInstances",        // EC2 write
};

// For backward compatibility with error sampling (indices)
const vector<int> PRIVILEGED = {4,5,9,10,11,12,13,15,20,23,24};

// ================= ROLES =================
enum Role { ADMIN, DEV, READONLY };

vector<vector<double>> ROLE_PROBS = {
    // ADMIN: IAM-heavy, STS, some S3, EC2 describe
    {
        0.05, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01,
        0.10, 0.06, 0.05, 0.02, 0.06, 0.02, 0.01, 0.07, 0.02, 0.05, 0.03, 0.02,
        0.07, 0.04,
        0.06, 0.04, 0.01, 0.01,
        0.03, 0.03, 0.02,
        0.02, 0.02,
        0.08,
    },
    // DEV: S3 read/write, Lambda heavy, EC2, minimal IAM
    {
        0.06, 0.11, 0.12, 0.02, 0.00, 0.01, 0.03,
        0.01, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.00, 0.01, 0.00, 0.00,
        0.04, 0.01,
        0.09, 0.06, 0.03, 0.02,
        0.17, 0.08, 0.06,
        0.01, 0.01,
        0.10,
    },
    // READONLY: List/Describe/Get only
    {
        0.14, 0.22, 0.00, 0.00, 0.00, 0.00, 0.04,
        0.06, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00, 0.04, 0.00, 0.05, 0.03, 0.02,
        0.05, 0.00,
        0.10, 0.07, 0.00, 0.00,
        0.00, 0.05, 0.04,
        0.02, 0.01,
        0.11,
    },
};

// ================= ATTACK CHAINS =================
vector<vector<string>> ATTACK_CHAINS = {
    // Chain 0: Credential Theft
    {"ConsoleLogin", "ListBuckets", "GetObject", "GetCallerIdentity",
     "ListUsers", "AssumeRole", "CreateAccessKey"},
    // Chain 1: Privilege Escalation
    {"ConsoleLogin", "GetCallerIdentity", "GetAccountSummary",
     "GetRolePolicy", "PutRolePolicy", "CreateAccessKey", "AssumeRole"},
    // Chain 2: Data Exfiltration
    {"ConsoleLogin", "ListBuckets", "GetCallerIdentity", "AssumeRole",
     "GetObject", "GetObject", "GetObject", "GetObject", "DeleteObject"},
    // Chain 3: Lateral Movement + EC2 Abuse
    {"ConsoleLogin", "DescribeInstances", "DescribeSecurityGroups",
     "GetCallerIdentity", "AssumeRole", "StartInstances", "InvokeFunction"},
    // Chain 4: Reconnaissance
    {"ConsoleLogin", "GetCallerIdentity", "ListUsers", "ListRoles",
     "DescribeTrails", "LookupEvents", "GetAccountPasswordPolicy", "GetAccountSummary"},
};

// ================= RANDOM ENGINE =================
mt19937 rng(42);

void set_seed(unsigned int s) { rng.seed(s); }
int rand_int(int l, int r) { return uniform_int_distribution<int>(l,r)(rng); }
double rand_double() { return uniform_real_distribution<double>(0.0,1.0)(rng); }

template<typename T>
const T& rand_choice(const vector<T>& v) { return v[rand_int(0,(int)v.size()-1)]; }

// ================= UUID v4 GENERATOR =================
string uuid4() {
    static uniform_int_distribution<int> hex(0,15);
    static uniform_int_distribution<int> var(8,11);
    ostringstream ss;
    auto h = [&](){ return "0123456789abcdef"[hex(rng)]; };
    auto v = [&](){ return "0123456789abcdef"[var(rng)]; };
    for(int i=0;i<8;i++) ss<<h(); ss<<'-';
    for(int i=0;i<4;i++) ss<<h(); ss<<'-';
    ss<<'4'; for(int i=0;i<3;i++) ss<<h(); ss<<'-';
    ss<<v(); for(int i=0;i<3;i++) ss<<h(); ss<<'-';
    for(int i=0;i<12;i++) ss<<h();
    return ss.str();
}

// ================= ISO 8601 TIMESTAMP =================
string to_iso8601(long epoch) {
    time_t t = (time_t)epoch;
    struct tm tm_info;
    gmtime_r(&t, &tm_info);
    char buf[25];
    strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_info);
    return string(buf);
}

// ================= IAM ARN GENERATOR =================
string make_arn(int user_id) {
    static vector<string> names = {
        "alice", "bob", "charlie", "diana", "eve", "frank", "grace", "henry",
        "irene", "jack", "karen", "liam", "maya", "noah", "olivia", "peter",
        "quinn", "rachel", "sam", "tara", "uma", "victor", "wendy", "xavier",
        "yara", "zoe", "aarav", "avadhoot", "bharat", "chetan", "devika",
    };
    string username = names[user_id % names.size()] + to_string(user_id / names.size() + 1);
    return "arn:aws:iam::" + ACCOUNT_ID + ":user/" + username;
}

// ================= ROLE ASSIGNMENT =================
Role assign_role() {
    double p = rand_double();
    if (p < 0.10) return ADMIN;
    if (p < 0.60) return DEV;
    return READONLY;
}

// ================= ACTION SAMPLING =================
int sample_normal_action(Role role) {
    const vector<double>& probs = ROLE_PROBS[role];
    double p = rand_double(), cum = 0.0;
    for (int i = 0; i < N_ACTIONS; i++) {
        cum += probs[i];
        if (p < cum) return i;
    }
    return N_ACTIONS - 1;
}

// ================= CIRCADIAN TIMING =================
long biased_session_start(Role role) {
    int day = rand_int(0, NUM_DAYS - 1);
    int dow = day % 7;
    if ((dow == 0 || dow == 6) && role != READONLY && rand_double() < 0.70) {
        day = rand_int(0, NUM_DAYS - 1);
        dow = day % 7;
    }
    double p = rand_double();
    int hour;
    if      (p < 0.40) hour = rand_int(8, 11);
    else if (p < 0.75) hour = rand_int(12, 17);
    else if (p < 0.90) hour = rand_int(18, 21);
    else               hour = rand_int(0, 7);
    return BASE_EPOCH + (long)day*86400 + hour*3600 + rand_int(0,59)*60 + rand_int(0,59);
}

// ================= INTER-EVENT TIMING =================
int sample_delta(bool is_anomaly) {
    if (is_anomaly) return rand_int(2, 20);
    double p = rand_double();
    if      (p < 0.60) return rand_int(5, 40);
    else if (p < 0.88) return rand_int(40, 180);
    else if (p < 0.97) return rand_int(180, 600);
    else               return rand_int(600, 1800);
}

// ================= ERROR CODE SAMPLING =================
string sample_error_dynamo(Role role, bool is_anomaly, int action_id) {
    bool is_priv = find(PRIVILEGED.begin(), PRIVILEGED.end(), action_id) != PRIVILEGED.end();
    double rate;
    switch(role) {
        case ADMIN:    rate = 0.02; break;
        case DEV:      rate = 0.05; break;
        case READONLY: rate = 0.12; break;
        default:       rate = 0.05;
    }
    if (is_priv && !is_anomaly) rate = min(rate + 0.08, 0.20);
    if (is_anomaly)             rate = 0.35;
    if (rand_double() >= rate) return "0";
    if (role == READONLY || is_anomaly) {
        vector<string> likely = {"AccessDenied", "NoSuchEntityException", "UnauthorizedOperation"};
        return rand_choice(likely);
    }
    return rand_choice(ERROR_CODES);
}

string to_s3_error(const string& dynamo_error) {
    return (dynamo_error == "0") ? "none" : dynamo_error;
}

// ================= JSON HELPERS =================
string json_str(const string& s) { return "\"" + s + "\""; }

// Format a double to N decimal places without trailing zeros (compact JSON)
string fmt_double(double v, int prec = 6) {
    ostringstream ss;
    ss << fixed << setprecision(prec) << v;
    string s = ss.str();
    // Strip trailing zeros after decimal point
    size_t dot = s.find('.');
    if (dot != string::npos) {
        size_t last = s.find_last_not_of('0');
        if (last != string::npos && last > dot)
            s = s.substr(0, last + 1);
        else if (last == dot)
            s = s.substr(0, dot); // all zeros after dot → remove dot too
    }
    return s;
}

// ================= FEATURE HELPERS =================
// These must match build_feature_matrix() in the LSTM scorer Lambda exactly.

// hour_sin / hour_cos: cyclical encoding of hour-of-day
// Input: hour in [0, 23]
// Output: value in [-1, 1] — 23h and 0h are adjacent in this encoding
double hour_sin(int hour) { return sin(2.0 * M_PI * hour / 24.0); }
double hour_cos(int hour) { return cos(2.0 * M_PI * hour / 24.0); }

// is_weekend: 1 if Saturday (6) or Sunday (0) in UTC
// BASE_EPOCH (2026-03-01) is a Sunday → day_of_week = (BASE_EPOCH/86400 + 4) % 7
// Standard epoch day 0 = Thursday (Jan 1 1970), so:
//   dow = (epoch_seconds / 86400 + 4) % 7   where 0=Sun, 1=Mon ... 6=Sat
int is_weekend_flag(long epoch_sec) {
    int dow = (int)((epoch_sec / 86400 + 4) % 7); // 0=Sun
    return (dow == 0 || dow == 6) ? 1 : 0;
}

// ================= EVENT STRUCT =================
struct Event {
    string event_id;
    string event_time;        // ISO 8601 "YYYY-MM-DDTHH:MM:SSZ"
    string event_name;        // CloudTrail eventName
    string user_arn;          // full IAM ARN
    string source_ip;
    string error_code_s3;     // 'none' or actual errorCode
    string error_code_ddb;    // '0'    or actual errorCode
    string user_agent;
    int    label;             // 0=normal, 1=attack
    long   abs_epoch;         // UTC seconds — used for sorting and feature computation

    // Pre-computed features (written to S3 training output)
    // action_id is NOT stored — derived by LabelEncoder at preprocessing time
    double time_delta_log;    // log1p(seconds since previous event for this user)
    double f_hour_sin;        // sin(2π·hour/24)
    double f_hour_cos;        // cos(2π·hour/24)
    int    f_is_weekend;      // 1 if Sat/Sun
    int    f_is_privileged;   // 1 if action in PRIVILEGED_SET
    double f_action_freq;     // fraction of times this action appears in user's
                              // current 50-event sliding window
};

// ================= MAIN =================
int main(int argc, char* argv[]) {
    if (argc >= 2) set_seed((unsigned int)atoi(argv[1]));

    vector<Event> all_events;
    all_events.reserve((long)NUM_USERS * SEQ_PER_USER * EVENTS_PER_SEQ);

    vector<Role>   user_roles(NUM_USERS);
    vector<string> user_arns(NUM_USERS);
    vector<string> user_ips(NUM_USERS);
    vector<string> user_agents_assigned(NUM_USERS);

    for (int u = 0; u < NUM_USERS; u++) {
        user_roles[u]           = assign_role();
        user_arns[u]            = make_arn(u);
        user_ips[u]             = rand_choice(SOURCE_IPS);
        user_agents_assigned[u] = rand_choice(USER_AGENTS);
    }

    int total_sessions = 0, anomaly_sessions = 0;

    for (int user = 0; user < NUM_USERS; user++) {
        Role          role  = user_roles[user];
        const string& arn   = user_arns[user];
        int user_anomaly_cap   = max(1, (int)(SEQ_PER_USER * 0.10));
        int user_anomaly_count = 0;

        for (int seq = 0; seq < SEQ_PER_USER; seq++) {
            bool is_anomaly = (user_anomaly_count < user_anomaly_cap) &&
                              (rand_double() < ANOMALY_RATIO);
            if (is_anomaly) user_anomaly_count++;
            total_sessions++;
            if (is_anomaly) anomaly_sessions++;

            const vector<string>& chain = rand_choice(ATTACK_CHAINS);
            long session_start = biased_session_start(role);
            long current_ts    = session_start;

            string session_ip;
            if (is_anomaly) {
                string attacker_ip;
                do { attacker_ip = rand_choice(SOURCE_IPS); }
                while (attacker_ip == user_ips[user]);
                session_ip = attacker_ip;
            } else {
                session_ip = (rand_double() < 0.90) ? user_ips[user] : rand_choice(SOURCE_IPS);
            }

            bool inject_login = !is_anomaly && (rand_double() < 0.80);

            for (int step = 0; step < EVENTS_PER_SEQ; step++) {
                string action_name;
                if (inject_login && step == 0) {
                    action_name = "ConsoleLogin";
                } else if (is_anomaly) {
                    action_name = chain[step % (int)chain.size()];
                } else {
                    action_name = ACTIONS[sample_normal_action(role)];
                }

                int action_id = 0;
                for (int i = 0; i < N_ACTIONS; i++)
                    if (ACTIONS[i] == action_name) { action_id = i; break; }

                current_ts += sample_delta(is_anomaly);

                string ts_iso  = to_iso8601(current_ts);
                string err_ddb = sample_error_dynamo(role, is_anomaly, action_id);
                string err_s3  = to_s3_error(err_ddb);
                string agent   = user_agents_assigned[user];

                // Temporal features (derived from abs_epoch)
                int hour = (int)((current_ts % 86400) / 3600);

                all_events.push_back({
                    uuid4(),
                    ts_iso,
                    action_name,
                    arn,
                    session_ip,
                    err_s3,
                    err_ddb,
                    agent,
                    is_anomaly ? 1 : 0,
                    current_ts,

                    // time_delta_log: placeholder 0.0 — computed in per-user pass below
                    0.0,
                    hour_sin(hour),
                    hour_cos(hour),
                    is_weekend_flag(current_ts),
                    (PRIVILEGED_SET.count(action_name) > 0) ? 1 : 0,
                    // action_freq: placeholder 0.0 — computed in per-user pass below
                    0.0,
                });
            }
        }
    }

    // Sort all events by absolute timestamp — mirrors real interleaved CloudTrail order
    sort(all_events.begin(), all_events.end(),
         [](const Event& a, const Event& b){ return a.abs_epoch < b.abs_epoch; });

    // ===== PER-USER FEATURE PASS =====
    // After global sort, iterate each user's events in chronological order to
    // compute time_delta_log and action_freq.
    //
    // This pass runs AFTER the global sort so that timestamps are in the same
    // order that generate_lstm_training_data.py will process them.
    //
    // action_freq: sliding window of size MAX_SEQ_LEN (50) over the user's
    // sorted event list. For event at index i:
    //   window = events[max(0, i - MAX_SEQ_LEN + 1) .. i]   (inclusive)
    //   freq   = count(action in window) / len(window)
    // This matches build_feature_matrix() which computes freq over the 50-event
    // window passed to the Lambda scorer.
    {
        // Build index: arn → list of positions in all_events
        map<string, vector<size_t>> user_indices;
        for (size_t i = 0; i < all_events.size(); i++)
            user_indices[all_events[i].user_arn].push_back(i);

        for (auto& [arn, indices] : user_indices) {
            // indices are already in sorted order because all_events is sorted
            long prev_epoch = -1;

            for (int pos = 0; pos < (int)indices.size(); pos++) {
                Event& ev = all_events[indices[pos]];

                // time_delta_log
                if (prev_epoch < 0) {
                    ev.time_delta_log = 0.0;
                } else {
                    double delta_sec = (double)(ev.abs_epoch - prev_epoch);
                    ev.time_delta_log = log1p(delta_sec);
                }
                prev_epoch = ev.abs_epoch;

                // action_freq: count occurrences of ev.event_name in sliding window
                int win_start = max(0, pos - MAX_SEQ_LEN + 1);
                int win_len   = pos - win_start + 1;
                int count     = 0;
                for (int w = win_start; w <= pos; w++) {
                    if (all_events[indices[w]].event_name == ev.event_name)
                        count++;
                }
                ev.f_action_freq = (double)count / win_len;
            }
        }
    }

    // ===== PATH A: S3 Training JSON =====
    // Format: JSON array, one object per event.
    // Includes all 7 pre-computed feature fields so preprocessing is a direct
    // read + LabelEncode(action_id) without re-deriving any temporal features.
    {
        ofstream fa("synthetic_s3_training.json");
        fa << "[\n";
        for (size_t i = 0; i < all_events.size(); i++) {
            const Event& e = all_events[i];
            fa << "  {"
               << "\"event_id\":"        << json_str(e.event_id)      << ","
               << "\"event_time\":"      << json_str(e.event_time)    << ","
               << "\"event_name\":"      << json_str(e.event_name)    << ","
               << "\"user_id\":"         << json_str(e.user_arn)      << ","
               << "\"source_ip\":"       << json_str(e.source_ip)     << ","
               << "\"error_code\":"      << json_str(e.error_code_s3) << ","
               << "\"user_agent\":"      << json_str(e.user_agent)    << ","
               << "\"label\":"           << e.label                   << ","
               // Pre-computed features (v4 additions)
               // action_id is derived at preprocessing time via LabelEncoder
               << "\"time_delta_log\":"  << fmt_double(e.time_delta_log, 6) << ","
               << "\"hour_sin\":"        << fmt_double(e.f_hour_sin, 6)     << ","
               << "\"hour_cos\":"        << fmt_double(e.f_hour_cos, 6)     << ","
               << "\"is_weekend\":"      << e.f_is_weekend                  << ","
               << "\"is_privileged\":"   << e.f_is_privileged               << ","
               << "\"action_freq\":"     << fmt_double(e.f_action_freq, 6)
               << "}";
            if (i + 1 < all_events.size()) fa << ",";
            fa << "\n";
        }
        fa << "]\n";
        fa.close();
    }

    // ===== PATH B: DynamoDB JSON =====
    // UNCHANGED from v3 — stores only {a, t, e}.
    // The Lambda scorer derives all 8 features at runtime via build_feature_matrix().
    {
        map<string, vector<const Event*>> user_events;
        for (const auto& e : all_events)
            user_events[e.user_arn].push_back(&e);

        ofstream fb("synthetic_dynamodb.json");
        fb << "[\n";
        bool first_user = true;

        for (auto& [arn, events] : user_events) {
            int start = max(0, (int)events.size() - MAX_SEQ_LEN);

            if (!first_user) fb << ",\n";
            first_user = false;

            int anomaly_count = 0;
            for (int i = start; i < (int)events.size(); i++)
                if (events[i]->label == 1) anomaly_count++;
            int window_size = (int)events.size() - start;
            double bt_score = 1.0 - (window_size > 0 ? (double)anomaly_count / window_size : 0.0);
            bt_score = (double)((int)(bt_score * 100 + 0.5)) / 100.0;

            fb << "  {\n";
            fb << "    \"user_arn\": {\"S\": " << json_str(arn) << "},\n";
            fb << "    \"behavior_trust_score\": {\"N\": \"" << bt_score << "\"},\n";
            fb << "    \"last_updated\": {\"S\": " << json_str(events.back()->event_time) << "},\n";
            fb << "    \"recent_events\": {\"L\": [\n";

            for (int i = start; i < (int)events.size(); i++) {
                const Event* ev = events[i];
                fb << "      {\"M\": {"
                   << "\"a\": {\"S\": " << json_str(ev->event_name)    << "}, "
                   << "\"t\": {\"S\": " << json_str(ev->event_time)    << "}, "
                   << "\"e\": {\"S\": " << json_str(ev->error_code_ddb)<< "}"
                   << "}}";
                if (i + 1 < (int)events.size()) fb << ",";
                fb << "\n";
            }

            fb << "    ]}\n";
            fb << "  }";
        }
        fb << "\n]\n";
        fb.close();
    }

    // ===== STATS =====
    long total_events = (long)all_events.size();
    double anomaly_pct = 100.0 * anomaly_sessions / total_sessions;

    cout << "✅ Synthetic dataset v4 generated\n\n";

    cout << "OUTPUT FILES:\n";
    cout << "  synthetic_s3_training.json  — Path A (training data source)\n";
    cout << "    Core fields  : event_id, event_time, event_name, user_id,\n";
    cout << "                   source_ip, error_code, user_agent, label\n";
    cout << "    Feature cols : time_delta_log, hour_sin, hour_cos,\n";
    cout << "                   is_weekend, is_privileged, action_freq\n";
    cout << "    Note         : action_id derived at preprocessing via LabelEncoder\n";
    cout << "    error_code   : 'none' when no error (matches processor default)\n\n";

    cout << "  synthetic_dynamodb.json     — Path B (DynamoDB table snapshot, UNCHANGED)\n";
    cout << "    Structure    : per-user records with recent_events [{a,t,e}]\n";
    cout << "    t: ISO 8601 string  (NOT Unix epoch)\n";
    cout << "    e: '0' or errorCode string  (NOT binary int)\n";
    cout << "    Features derived at inference time by build_feature_matrix()\n\n";

    cout << "STATS:\n";
    cout << "  Total events    : " << total_events << "\n";
    cout << "  Total sessions  : " << total_sessions << "\n";
    cout << "  Anomaly sessions: " << anomaly_sessions
         << " (" << anomaly_pct << "%)\n\n";

    cout << "ACTION VOCABULARY (" << N_ACTIONS << " real CloudTrail eventNames):\n";
    for (int i = 0; i < N_ACTIONS; i++)
        cout << "  " << i << "\t" << ACTIONS[i] << "\n";

    cout << "\nFEATURE SCHEMA — input shape (50, 8) per LSTM window:\n";
    cout << "  #  Feature          Source          Notes\n";
    cout << "  0  action_id        LabelEncoder    fit train only; 0 = <UNK>\n";
    cout << "  1  time_delta_log   time_delta_log  log1p(seconds since prev event)\n";
    cout << "  2  error_flag       error_code      0 if 'none'/'0', else 1\n";
    cout << "  3  hour_sin         hour_sin        sin(2π·hour/24)\n";
    cout << "  4  hour_cos         hour_cos        cos(2π·hour/24)\n";
    cout << "  5  is_weekend       is_weekend      1 if Sat/Sun UTC\n";
    cout << "  6  is_privileged    is_privileged   1 if action in PRIVILEGED_SET\n";
    cout << "  7  action_freq      action_freq     fraction in user's 50-event window\n";

    cout << "\nPREPROCESSING CONTRACT (generate_lstm_training_data.py):\n";
    cout << "  READ:       synthetic_s3_training.json\n";
    cout << "  GROUP BY:   user_id (full ARN)\n";
    cout << "  SORT BY:    event_time (ISO 8601 — lexicographic sort is safe)\n";
    cout << "  action_id:  LabelEncoder — fit train only, index 0 = <UNK>\n";
    cout << "  error_flag: 0 if error_code in ('none','0') else 1\n";
    cout << "  All other features read directly from pre-computed columns\n";
    cout << "  WINDOW:     size=50, stride=1\n";
    cout << "  LABEL:      1 if any event in window has label==1\n";
    cout << "  SPLIT:      70/15/15 time-ordered, no shuffle\n";

    return 0;
}
