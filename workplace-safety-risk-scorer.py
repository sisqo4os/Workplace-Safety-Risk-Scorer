"""
workplace-safety-risk-scorer.py  —  OpenGradient Verifiable AI Model #063
==========================================================
NAME    : Workplace Safety Risk Scorer
DESC    : Scores workplace safety risk from 0.0 (safe) to 1.0 (critical).
USE     : Construction, manufacturing, EHS compliance platforms.

INPUT   : 'safety_feat'  shape [1, 5]  float32
#   [0] near_miss_frequency
#   [1] equipment_age_norm
#   [2] training_compliance
#   [3] fatigue_indicators
#   [4] hazard_exposure
OUTPUT  : 'risk_score'  shape [1, 1]  float32
#   [0] risk_score

ARCH    : safety_feat[1,5] -> MatMul W[5,1] -> Add B[1,1] -> Sigmoid -> risk_score[1,1]
OPSET   : 13  |  IR: 7

PLAYGROUND JSON:
  {"safety_feat": [[0.0, 0.0, 0.0, 0.0, 0.0]]}

RUN     : pip install opengradient python-dotenv numpy && python workplace-safety-risk-scorer.py
"""
import os, numpy as np
from dotenv import load_dotenv
load_dotenv()

PRIVATE_KEY   = os.getenv("PRIVATE_KEY", "0xYOUR_PRIVATE_KEY")
MODEL_CID     = os.getenv("MODEL_CID_063", os.getenv("MODEL_CID", "PASTE_CID_MODEL_063"))
FEATURE_NAMES = ['near_miss_frequency', 'equipment_age_norm', 'training_compliance', 'fatigue_indicators', 'hazard_exposure']
OUTPUT_NAMES  = ['risk_score']
IN_NAME       = 'safety_feat'
OUT_NAME      = 'risk_score'


def extract(values):
    assert len(values)==5, f"Need 5 values, got {len(values)}"
    return np.array([values], dtype=np.float32)


def run_local(values):
    W = np.array([[2.0], [1.5], [-1.5], [1.0], [1.8]], dtype=np.float32)
    B = np.array([[0.0]], dtype=np.float32)
    s = (1/(1+np.exp(-(extract(values)@W+B)))).flatten()
    t = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),"tx_hash":"LOCAL","mode":"local"}


def run_onchain(values):
    import opengradient as og
    c = og.Client(private_key=PRIVATE_KEY)
    r = c.inference.infer(model_cid=MODEL_CID,
            model_input={IN_NAME: extract(values)},
            inference_mode=og.InferenceMode.VANILLA)
    raw = r.model_output.get(OUT_NAME) or list(r.model_output.values())[0]
    s   = np.array(raw).flatten()
    t   = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),
            "tx_hash":r.transaction_hash,
            "explorer":f"https://explorer.opengradient.ai/tx/{r.transaction_hash}",
            "mode":"onchain"}


def show(res, vals):
    print(f"\n  #063 Workplace Safety Risk Scorer")
    for n,v in zip(FEATURE_NAMES,vals): print(f"    {n:<38} = {v}")
    print(f"  Prediction : {res['prediction']}")
    print(f"  Confidence : {res['confidence']:.1%}")
    print(f"  Scores     : {res['scores']}")
    if res["mode"]=="onchain":
        print(f"  TX Hash    : {res['tx_hash']}")
        print(f"  Explorer   : {res.get('explorer','')}")
    else: print("  [LOCAL MODE — add .env with PRIVATE_KEY + MODEL_CID_063]")


def main():
    use_chain = PRIVATE_KEY!="0xYOUR_PRIVATE_KEY" and MODEL_CID!="PASTE_CID_MODEL_063"
    sample = [1.0, 1.0, 1.0, 1.0, 1.0]
    res = run_onchain(sample) if use_chain else run_local(sample)
    show(res, sample)
    while True:
        try: raw = input(f"  Input (5 values): ").strip()
        except (EOFError,KeyboardInterrupt): break
        if raw.lower() in ("q","quit"): break
        try:
            vals = [float(x.strip()) for x in raw.split(",")]
            show(run_onchain(vals) if use_chain else run_local(vals), vals)
        except Exception as e: print(f"  Error: {e}")

if __name__=="__main__": main()