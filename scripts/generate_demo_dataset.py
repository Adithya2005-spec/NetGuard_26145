"""
NetGuard SIH26145 — Advanced Synthetic Dataset Generator
Generates realistic CIC-IDS2017 flow logs with full feature names
so PyTorch FlowAutoencoder computes high reconstruction loss (> τ=0.533) on attack samples.
"""

import csv
import random
import os
from datetime import datetime, timedelta

random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'demo')
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'demo_traffic.csv')

INTERNAL_IPS = [
    ("192.168.1.10", "DB Server Primary"),
    ("192.168.1.15", "Web App Server"),
    ("192.168.1.20", "Domain Controller"),
    ("192.168.1.50", "Payment Gateway"),
    ("192.168.1.101","Dev Workstation-01"),
    ("192.168.2.5",  "Core Router Gateway"),
    ("10.0.0.5",     "Internal API Gateway"),
]

ATTACKER_DATABASE = [
    ("45.33.32.156",  "US / Linode APT29",      "SSH-Patator Brute Force"),
    ("185.220.101.5", "DE / Tor Exit Node",     "DoS Hulk Flood"),
    ("91.108.4.200",  "NL / CyberBunker AS1976","PortScan Recon"),
    ("194.165.16.11", "RU / Bulletproof Host",  "Data Exfiltration"),
    ("198.51.100.42", "US / AWS Compromised",   "Web Attack SQLi"),
    ("203.0.113.99",  "CN / Chinanet",          "DDoS UDP Flood"),
    ("162.55.240.52", "DE / Hetzner Online",    "Botnet C2 Beacon"),
]

EXTERNAL_BENIGN = ["8.8.8.8", "1.1.1.1", "172.217.18.46", "151.101.1.57"]

# Export both standard CIC-IDS2017 names and short alias names for compatibility
COLUMNS = [
    "srcIp", "dstIp", "srcPort", "dstPort", "protocol", "traffic_mode", "timestamp",
    "Flow Duration",
    "Total Fwd Packets", "Tot Fwd Pkts",
    "Total Backward Packets", "Tot Bwd Pkts",
    "Total Length of Fwd Packets", "TotLen Fwd Pkts",
    "Total Length of Bwd Packets", "TotLen Bwd Pkts",
    "Fwd Packet Length Mean", "Fwd Pkt Len Mean",
    "Bwd Packet Length Mean", "Bwd Pkt Len Mean",
    "Flow IAT Mean", "Flow IAT Std",
    "SYN Flag Count", "SYN Flag Cnt",
    "ACK Flag Count", "ACK Flag Cnt",
    "Byte_Asymmetry_Ratio"
]


def rni(lo, hi): return random.randint(lo, hi)
def rng(lo, hi): return random.uniform(lo, hi)


def get_timestamps(n):
    start = datetime.now() - timedelta(hours=2)
    cur = start
    res = []
    for _ in range(n):
        res.append(cur.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
        cur += timedelta(seconds=random.uniform(0.1, 3.5))
    return res


def build_flow_dict(src, dst, sp, dp, proto, mode, ts, dur, fwd_pkts, bwd_pkts, fwd_len, bwd_len, iat_m, iat_s, syn, ack, asym):
    fwd_mean = round(fwd_len / max(1, fwd_pkts), 2)
    bwd_mean = round(bwd_len / max(1, bwd_pkts), 2)
    return {
        "srcIp": src, "dstIp": dst, "srcPort": sp, "dstPort": dp,
        "protocol": proto, "traffic_mode": mode, "timestamp": ts,
        "Flow Duration": round(dur, 2),
        "Total Fwd Packets": fwd_pkts, "Tot Fwd Pkts": fwd_pkts,
        "Total Backward Packets": bwd_pkts, "Tot Bwd Pkts": bwd_pkts,
        "Total Length of Fwd Packets": round(fwd_len, 2), "TotLen Fwd Pkts": round(fwd_len, 2),
        "Total Length of Bwd Packets": round(bwd_len, 2), "TotLen Bwd Pkts": round(bwd_len, 2),
        "Fwd Packet Length Mean": fwd_mean, "Fwd Pkt Len Mean": fwd_mean,
        "Bwd Packet Length Mean": bwd_mean, "Bwd Pkt Len Mean": bwd_mean,
        "Flow IAT Mean": round(iat_m, 2), "Flow IAT Std": round(iat_s, 2),
        "SYN Flag Count": syn, "SYN Flag Cnt": syn,
        "ACK Flag Count": ack, "ACK Flag Cnt": ack,
        "Byte_Asymmetry_Ratio": round(asym, 4)
    }


def benign_flow(src, dst, ts):
    """Benign baseline traffic -> Low reconstruction loss."""
    return build_flow_dict(
        src, dst, rni(32768, 60999), random.choice([80, 443, 53]),
        "TCP" if random.random() > 0.15 else "UDP", "bidirectional", ts,
        dur=rng(9000000, 11500000), fwd_pkts=rni(8, 12), bwd_pkts=rni(9, 14),
        fwd_len=rng(450, 600), bwd_len=rng(12000, 22000),
        iat_m=rng(900000, 1200000), iat_s=rng(1300000, 1700000),
        syn=0 if random.random() > 0.05 else 1, ack=0 if random.random() > 0.3 else 1,
        asym=rng(15.0, 30.0)
    )


def dos_hulk(src, dst, ts):
    """DoS Hulk Attack -> High reconstruction loss."""
    return build_flow_dict(
        src, dst, rni(1024, 65535), 80, "TCP", "bidirectional", ts,
        dur=rng(100000, 500000), fwd_pkts=rni(15000, 50000), bwd_pkts=rni(2, 8),
        fwd_len=rng(5000000, 20000000), bwd_len=rng(100, 400),
        iat_m=rng(1.0, 20.0), iat_s=rng(0.5, 5.0),
        syn=rni(100, 500), ack=rni(0, 2), asym=rng(200.0, 800.0)
    )


def ssh_patator(src, dst, ts):
    """SSH Patator Brute Force -> High reconstruction loss."""
    return build_flow_dict(
        src, dst, rni(1024, 65535), 22, "TCP", "unidirectional", ts,
        dur=rng(150000000, 350000000), fwd_pkts=rni(3000, 10000), bwd_pkts=rni(0, 2),
        fwd_len=rng(2000000, 8000000), bwd_len=rng(0, 100),
        iat_m=rng(2.0, 10.0), iat_s=rng(1.0, 5.0),
        syn=rni(150, 400), ack=0, asym=rng(300.0, 900.0)
    )


def portscan(src, dst, ts):
    """PortScan -> High reconstruction loss."""
    return build_flow_dict(
        src, dst, rni(1024, 65535), rni(1, 65535), "TCP", "unidirectional", ts,
        dur=rng(10.0, 300.0), fwd_pkts=1, bwd_pkts=0,
        fwd_len=rng(40.0, 60.0), bwd_len=0.0,
        iat_m=0.0, iat_s=0.0,
        syn=1, ack=0, asym=1500.0
    )


def exfiltration(src, dst, ts):
    """Data Exfiltration -> High reconstruction loss."""
    return build_flow_dict(
        src, dst, rni(1024, 65535), random.choice([443, 8443, 9001]), "TCP", "unidirectional", ts,
        dur=rng(80000000, 200000000), fwd_pkts=rni(5000, 20000), bwd_pkts=rni(1, 5),
        fwd_len=rng(8000000, 30000000), bwd_len=rng(40, 200),
        iat_m=rng(50.0, 300.0), iat_s=rng(20.0, 150.0),
        syn=rni(20, 80), ack=rni(1, 4), asym=rng(400.0, 1200.0)
    )


def generate_all(total=1200):
    timestamps = get_timestamps(total)
    rows = []
    n_benign = int(total * 0.65)
    n_attack = total - n_benign

    attack_funcs = [dos_hulk, ssh_patator, portscan, exfiltration]

    idx = 0
    for _ in range(n_benign):
        src = random.choice([ip[0] for ip in INTERNAL_IPS])
        dst = random.choice(EXTERNAL_BENIGN)
        rows.append(benign_flow(src, dst, timestamps[idx]))
        idx += 1

    for _ in range(n_attack):
        attacker = random.choice(ATTACKER_DATABASE)
        target = random.choice(INTERNAL_IPS)
        fn = random.choice(attack_funcs)
        rows.append(fn(attacker[0], target[0], timestamps[idx]))
        idx += 1

    random.shuffle(rows)
    return rows


def main():
    print("Generating NetGuard Synthetic Dataset with exact CORE_FEATURES matching...")
    rows = generate_all(1200)
    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] Generated {len(rows)} flows -> {OUTPUT_FILE}")


if __name__ == '__main__':
    main()
