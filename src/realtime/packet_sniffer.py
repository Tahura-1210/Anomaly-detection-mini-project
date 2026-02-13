import os
import time
from scapy.all import sniff, IP, TCP, UDP, Raw  # requires scapy
from realtime_predictor import predict_and_alert  # relative import

# BASE directory (scapy file run from same folder usually)
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

print("Packet sniffer loaded. Make sure to run as Administrator if on Windows.")

def pkt_to_sample(pkt):
    """
    Very lightweight feature extraction for single-packet flows.
    Fill other features with zeros; predictor will handle ordering.
    """
    sample = {}
    try:
        if IP in pkt:
            ip = pkt[IP]
            sample["Flow Duration"] = 1
            sample["Total Fwd Packets"] = 1
            sample["Total Backward Packets"] = 0
            sample["Total Length of Fwd Packets"] = len(pkt)
            sample["Flow Bytes/s"] = len(pkt)
            # ports
            if TCP in pkt:
                sample["Destination Port"] = int(pkt[TCP].dport)
                sample["Source Port"] = int(pkt[TCP].sport)
            elif UDP in pkt:
                sample["Destination Port"] = int(pkt[UDP].dport)
                sample["Source Port"] = int(pkt[UDP].sport)
            # flags heuristics
            if TCP in pkt:
                flags = pkt[TCP].flags
                # set SYN/ACK/PSH counts heuristically
                sample["SYN Flag Count"] = int(bool(flags & 0x02))
                sample["ACK Flag Count"] = int(bool(flags & 0x10))
                sample["PSH Flag Count"] = int(bool(flags & 0x08))
    except Exception as e:
        print("pkt->sample err:", e)
    return sample

def handle(pkt):
    try:
        sample = pkt_to_sample(pkt)
        res = predict_and_alert(sample, threshold=0.7, write_alert=True)
        if res["pred"] == 1:
            print("[ALERT]", res)
    except Exception as e:
        print("handle error:", e)

if __name__ == "__main__":
    print("Starting sniff (Ctrl+C to stop)...")
    sniff(prn=handle, store=False)
