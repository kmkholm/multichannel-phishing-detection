"""Protocol B (constructed multi-channel scenarios), rule-based mitigation engine and
single-sample latency.  Reads the checkpoints written by train.py.

  python eval_b.py full [linear_gate no_ccka no_kan]
"""
import os, re, sys, json, time
import numpy as np, torch
import train as T

OUT = os.path.join(T.ROOT, "runs", "protocol_b"); os.makedirs(OUT, exist_ok=True)
TYPES = [(("sms", "url"), 200), (("sms", "email"), 100), (("url", "email"), 100), (("sms", "url", "voice"), 100)]
SLOT = {"sms": 0, "url": 1, "email": 2, "voice": 3}


def build_scenarios(corp):
    """500 scenarios from the TEST splits only; half phishing, half legitimate; fixed seed."""
    rng = np.random.RandomState(T.SEED); S = []
    for combo, n in TYPES:
        for k in range(n):
            lab = k % 2; parts = {}
            for g in combo:
                ds = T.GROUP[g][rng.randint(len(T.GROUP[g]))]; c = corp[ds]; pool = c.idx["test"]; y = c.y[pool].cpu().numpy()
                cand = pool[(y == 1) if (ds == "sms_phish" and lab == 1) else ((y > 0) == lab)]
                parts[g] = (ds, int(rng.choice(cand)))
            S.append({"type": "+".join(combo), "label": lab, "parts": parts})
    return S


@torch.no_grad()
def run_variant(v, corp, S):
    T.USE_KAN = v != "no_kan"; m = T.Unified(v).to(T.DEV)
    m.load_state_dict(torch.load(os.path.join(T.CKPT, f"unified_{v}.pt"))); m.eval()
    rows = []
    for s in S:
        batch = {SLOT[g]: corp[ds].get([i]) for g, (ds, i) in s["parts"].items()}
        with torch.autocast("cuda", dtype=torch.float16):
            _, out = m(batch)
        p = torch.softmax(out["uni"].float(), -1)[0, 1].item()
        rows.append({"p": p, "pred": int(p > 0.5), "gate": out["gate"][0].float().cpu().tolist(), "sev": out["sev"][0].item(),
                     "att": out["att"][0].float().cpu().tolist() if "att" in out else None})
    return m, rows


URL_RE = re.compile(r"(?:https?://|www\.)[^\s\"'<>]+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|info|biz|co|ly|me|tk)\b[^\s\"'<>]*", re.I)
MAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"\+?\d[\d\s-]{7,}\d")
dom = lambda u: re.sub(r"^https?://", "", u.lower()).split("/")[0].split("@")[-1].removeprefix("www.")


def iocs(text):
    mails = set(m.lower() for m in MAIL_RE.findall(text)); t2 = MAIL_RE.sub(" ", text)
    return {"url": set(dom(u) for u in URL_RE.findall(t2)), "mail": mails, "phone": set(re.sub(r"[\s-]", "", p) for p in PHONE_RE.findall(t2))}


def mitigation(S, rows, texts):
    """Rule-based engine: IOC extraction, blacklists, cross-channel correlation, one report per flagged scenario."""
    bl = {"url": set(), "phone": set(), "mail": set()}; alerts = reports = 0
    pair = {"sms-url": [0, 0], "sms-email": [0, 0], "url-email": [0, 0], "voice-sms": [0, 0]}; camp = [0, 0]
    for k, (s, r) in enumerate(zip(S, rows)):
        if s["label"] == 0 and r["pred"] == 0: continue
        dmn = f"secure-update{k}.account-verify.com"; ph = f"+9627{90000000 + k * 7919 % 9999999:08d}"[:13]
        tx = {}
        for g, (ds, i) in s["parts"].items():
            base = texts[ds][i] if ds in texts else ""
            tx[g] = base + (f" call {ph}" if g == "voice" else f" http://{dmn}/login") + (f" {ph}" if g == "sms" and "voice" in s["parts"] else "")
        E = {g: iocs(t) for g, t in tx.items()}; flagged = r["pred"] == 1; linked = 0
        for name, (a, b, kind) in {"sms-url": ("sms", "url", "url"), "sms-email": ("sms", "email", "url"), "url-email": ("url", "email", "url"),
                                   "voice-sms": ("voice", "sms", "phone")}.items():
            if a in E and b in E and s["label"] == 1:
                pair[name][1] += 1; ok = flagged and bool(E[a][kind] & E[b][kind]); pair[name][0] += ok; linked += ok
                alerts += ok
        if s["label"] == 1: camp[1] += 1; camp[0] += int(flagged and linked > 0)
        if flagged:
            reports += 1
            for e in E.values():
                for kk in bl: bl[kk] |= e[kk]
    return {"pair_rate": {k: v[0] / max(v[1], 1) for k, v in pair.items()}, "pair_counts": pair, "campaign_rate": camp[0] / camp[1], "campaign_counts": camp,
            "url_blacklist": len(bl["url"]), "phone_blacklist": len(bl["phone"]), "email_blacklist": len(bl["mail"]), "alerts": alerts, "reports": reports}


@torch.no_grad()
def latency(model, corp, ds, n=200):
    idx = corp[ds].idx["test"][:n]; f = lambda i: model({T.CH[ds]: corp[ds].get([i])})
    for i in idx[:20]:
        with torch.autocast("cuda", dtype=torch.float16): f(i)
    torch.cuda.synchronize(); t = time.time()
    for i in idx:
        with torch.autocast("cuda", dtype=torch.float16): f(i)
    torch.cuda.synchronize(); return (time.time() - t) / len(idx) * 1000



if __name__ == "__main__":
    variants = sys.argv[1:] or ["full"]
    corp = {d: T.Corpus(d) for d in T.DS}; S = build_scenarios(corp); res = {}
    for v in variants:
        m, rows = run_variant(v, corp, S); y = np.array([s["label"] for s in S]); p = np.array([r["pred"] for r in rows])
        r = {"acc": float((p == y).mean()), "by_type": {}, "n": len(S)}
        for combo, _ in TYPES:
            t = "+".join(combo); sel = [k for k, s in enumerate(S) if s["type"] == t]
            r["by_type"][t] = {"acc": float((p[sel] == y[sel]).mean()), "n": len(sel),
                               "gate_phish": np.mean([rows[k]["gate"] for k in sel if y[k] == 1], 0).tolist(),
                               "gate_legit": np.mean([rows[k]["gate"] for k in sel if y[k] == 0], 0).tolist()}
            if rows[0]["att"] is not None:
                r["by_type"][t]["att_phish"] = np.mean([rows[k]["att"] for k in sel if y[k] == 1], 0).tolist()
                r["by_type"][t]["att_legit"] = np.mean([rows[k]["att"] for k in sel if y[k] == 0], 0).tolist()
        if v == "full":
            texts = {d: np.load(os.path.join(T.C, d + ".npz"), allow_pickle=True)["text"] for d in ["sms_phish", "sms_spam", "url2", "email", "voice_ar", "voice_ko"]}
            r["mitigation"] = mitigation(S, rows, texts)
            r["latency_ms"] = {d: latency(m, corp, d) for d in T.DS}
        res[v] = r; del m; torch.cuda.empty_cache()
        print(v, "scenario acc", round(r["acc"], 4), {t: round(x["acc"], 4) for t, x in r["by_type"].items()}, flush=True)
    if "full" in res:                                   # latency of the standalone experts (tuned configurations)
        lat = {}
        for d, tag, w in [("sms_phish", "_lr3e4", 256), ("sms_spam", "_lr3e4d3", 256), ("url1", "_w256", 256), ("url2", "", 256), ("email", "", 256),
                          ("voice_ar", "", 256), ("voice_ko", "", 256)]:
            T.USE_KAN = True; T.URLW = w; m = T.Standalone(d).to(T.DEV); m.load_state_dict(torch.load(os.path.join(T.CKPT, f"expert_{d}{tag}.pt"))); m.eval()
            lat[d] = latency(m, corp, d); del m
        res["expert_latency_ms"] = lat
        print("mitigation", {k: v for k, v in res["full"]["mitigation"].items()}); print("latency unified", res["full"]["latency_ms"]); print("latency expert", lat)
    old = json.load(open(os.path.join(OUT, "results.json"))) if os.path.exists(os.path.join(OUT, "results.json")) else {}
    old.update(res); json.dump(old, open(os.path.join(OUT, "results.json"), "w"))
