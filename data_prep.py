"""Data preparation for the seven public corpora.
Builds one cache folder with, per corpus: texts / features / labels and a fixed
stratified 70/10/20 split (seed 42).  Heavy frozen encoders are run once here.
"""
import os, re, io, sys, json, hashlib, tarfile, mailbox, random, zipfile
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW = os.path.join(os.environ.get("DATA_DIR", "data"), "raw")   # see README for the expected layout
P = RAW
OUT = os.path.join(os.environ.get("DATA_DIR", "data"), "cache"); os.makedirs(OUT, exist_ok=True)


def split_idx(strat, seed=SEED):
    idx = np.arange(len(strat))
    tr, te = train_test_split(idx, test_size=0.20, random_state=seed, stratify=strat)
    tr, va = train_test_split(tr, test_size=0.125, random_state=seed, stratify=np.asarray(strat)[tr])
    s = np.zeros(len(strat), dtype=np.int8); s[va] = 1; s[te] = 2
    return s


def save(name, **kw):
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **kw)
    y, s = kw["y"], kw["split"]
    info = {"n": int(len(y)), "classes": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            "train": int((s == 0).sum()), "val": int((s == 1).sum()), "test": int((s == 2).sum()),
            "test_classes": {int(k): int(v) for k, v in zip(*np.unique(y[s == 2], return_counts=True))}}
    json.dump(info, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
    print(name, info, flush=True)


URL_RE = re.compile(r"(https?://|www\.)\S+|\b[\w-]+\.(com|net|org|co|info|biz|uk|ly|me|tk)\b", re.I)
MAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(\+?\d[\d\s-]{6,}\d)")


def sms_meta(texts):
    return np.array([[bool(URL_RE.search(t)), bool(MAIL_RE.search(t)), bool(PHONE_RE.search(t))] for t in texts], dtype=np.float32)


# ------------------------------------------------------------------ SMS
def prep_sms():
    z = zipfile.ZipFile(os.path.join(P, "smishing", "SMS Spam Collection Dataset.zip"))
    d = pd.read_csv(io.BytesIO(z.read("spam.csv")), encoding="latin-1")[["v1", "v2"]].dropna()
    y = (d.v1.str.lower() == "spam").astype(int).values
    t = d.v2.astype(str).values
    save("sms_spam", text=t, y=y, feat=sms_meta(t), split=split_idx(y))
    d = pd.read_csv(os.path.join(P, "smishing", "SMS PHISHING DATASET FOR MACHINE LEARNING AND PATTERN RECOGNITION", "Dataset_5971.csv"))
    lab = d.LABEL.str.lower().map({"ham": 0, "smishing": 1, "spam": 2}).values
    yn = lambda c: (d[c].astype(str).str.lower() == "yes").values
    feat = np.stack([yn("URL"), yn("EMAIL"), yn("PHONE")], 1).astype(np.float32)
    save("sms_phish", text=d.TEXT.astype(str).values, y=lab, feat=feat, split=split_idx(lab))


# ------------------------------------------------------------------ URL
def select_features(X, y, tr, k):
    """Ensemble selection on the training split only: mean rank of mutual information and RF importance."""
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.RandomState(SEED); sub = rng.choice(tr, min(len(tr), 40000), replace=False)
    mi = mutual_info_classif(X[sub], y[sub], random_state=SEED)
    rf = RandomForestClassifier(200, n_jobs=-1, random_state=SEED).fit(X[sub], y[sub]).feature_importances_
    rank = (-mi).argsort().argsort() + (-rf).argsort().argsort()
    return np.sort(rank.argsort()[:k])


def prep_url():
    d = pd.read_csv(os.path.join(P, "phishing", "dataset_full.csv"))
    y = d.phishing.values.astype(int); X = d.drop(columns=["phishing"]).values.astype(np.float32)
    s = split_idx(y); sel = select_features(X, y, np.where(s == 0)[0], 57); X = X[:, sel]
    mu, sd = X[s == 0].mean(0), X[s == 0].std(0) + 1e-6
    save("url1", y=y, feat=np.clip((X - mu) / sd, -10, 10).astype(np.float32), split=s,
         cols=np.array(d.drop(columns=["phishing"]).columns[sel]))
    d = pd.read_csv(os.path.join(P, "phishing", "PhiUSIIL_Phishing_URL_Dataset.csv"))
    y = (1 - d.label.values).astype(int)                       # file: 1 = legitimate -> here 1 = phishing
    num = d.drop(columns=["label"]).select_dtypes("number")
    X = num.values.astype(np.float32); s = split_idx(y)
    sel = select_features(X, y, np.where(s == 0)[0], 47); X = X[:, sel]
    mu, sd = X[s == 0].mean(0), X[s == 0].std(0) + 1e-6
    save("url2", y=y, feat=np.clip((X - mu) / sd, -10, 10).astype(np.float32), split=s,
         cols=np.array(num.columns[sel]), text=d.URL.astype(str).values)


# ------------------------------------------------------------------ Email
TAG_RE = re.compile(r"<[^>]+>"); WS_RE = re.compile(r"\s+")
URG = ["urgent", "immediately", "verify", "suspend", "confirm", "account", "password", "click", "update", "security",
       "limited", "expire", "bank", "login", "alert"]


def msg_parts(m):
    subj = str(m.get("Subject", "") or ""); plain, html, natt = [], [], 0
    for part in m.walk():
        ct = part.get_content_type()
        if part.get_filename(): natt += 1; continue
        if ct in ("text/plain", "text/html"):
            try:
                b = part.get_payload(decode=True)
                tx = b.decode(part.get_content_charset() or "latin-1", "replace") if b else ""
            except Exception:
                tx = ""
            (html if ct == "text/html" else plain).append(tx)
    raw_html = " ".join(html); body = " ".join(plain) if plain else TAG_RE.sub(" ", raw_html)
    body = WS_RE.sub(" ", TAG_RE.sub(" ", body)).strip()
    return subj, body, raw_html, natt, m


def email_feats(subj, body, raw_html, natt, m):
    low = (subj + " " + body).lower(); nw = max(len(low.split()), 1)
    links = re.findall(r"https?://[^\s\"'<>]+", raw_html + " " + body)
    doms = {re.sub(r"^https?://", "", u).split("/")[0].lower() for u in links}
    to = str(m.get("To", "") or ""); cc = str(m.get("Cc", "") or "")
    f = [len(raw_html) / (len(raw_html) + len(body) + 1.0), float(bool(raw_html)), np.log1p(len(links)), np.log1p(len(doms)),
         float(any(re.match(r"^\d+\.\d+\.\d+\.\d+", x) for x in doms)), float(natt > 0),
         sum(low.count(k) for k in URG) / nw, np.log1p(len(body)), np.log1p(len(subj)),
         low.count("!") / nw, float("<form" in raw_html.lower()), np.log1p(raw_html.lower().count("<img")),
         np.log1p(to.count("@")), np.log1p(cc.count("@")), float(bool(m.get("Reply-To"))),
         float(subj.lower().startswith(("re:", "fw:", "fwd:"))), sum(c.isupper() for c in subj) / (len(subj) + 1.0),
         float("@" in "".join(links)), np.log1p(sum(ch.isdigit() for ch in body)) / 10.0, float(bool(re.search(r"\$|usd|eur|£", low)))]
    return f


def prep_email():
    rows = []
    for k in range(4):
        fp = os.path.join(RAW, "nazario", f"phishing{k}.mbox")
        mb = mailbox.mbox(fp)
        for m in mb:
            try: rows.append((1,) + msg_parts(m))
            except Exception: pass
    n_ph_raw = len(rows)
    import email
    rng = random.Random(SEED); pool = []; seen = 0
    with tarfile.open(os.path.join(RAW, "enron", "enron_mail_20150507.tar.gz"), "r:gz") as tf:
        for ti in tf:
            if not ti.isfile(): continue
            seen += 1
            if len(pool) < 30000: pool.append(tf.extractfile(ti).read())
            else:
                j = rng.randrange(seen)
                if j < 30000: pool[j] = tf.extractfile(ti).read()
    for b in pool:
        try: rows.append((0,) + msg_parts(email.message_from_bytes(b)))
        except Exception: pass
    seen_h, keep = set(), []
    for r in rows:                                           # de-duplicate (SHA-256 of body) and drop trivial bodies
        h = hashlib.sha256(r[2].encode("utf-8", "replace")).hexdigest()
        if h in seen_h or len(r[2].split()) < 20: continue
        seen_h.add(h); keep.append(r)
    ph = [r for r in keep if r[0] == 1]; lg = [r for r in keep if r[0] == 0]
    rng.shuffle(lg); lg = lg[: int(round(len(ph) * 6952 / 4103))]   # fixed legitimate:phishing ratio
    keep = ph + lg
    y = np.array([r[0] for r in keep]); text = np.array([(r[1] + " [SEP] " + r[2])[:6000] for r in keep])
    F = np.array([email_feats(*r[1:]) for r in keep], dtype=np.float32); s = split_idx(y)
    mu, sd = F[s == 0].mean(0), F[s == 0].std(0) + 1e-6
    save("email", text=text, y=y, feat=((F - mu) / sd).astype(np.float32), split=s)
    json.dump({"nazario_raw": n_ph_raw, "enron_files_seen": seen, "phishing_kept": len(ph), "legit_kept": len(lg)},
              open(os.path.join(OUT, "email_build.json"), "w"))


# ------------------------------------------------------------------ Voice
KO_LEX = [["즉시", "지금 바로", "당장", "오늘 안", "오늘까지", "빨리", "급하", "긴급", "서둘러"],
          ["계좌번호", "비밀번호", "주민번호", "주민등록번호", "인증번호", "카드번호", "보안카드", "OTP", "공인인증서", "개인정보"],
          ["대출", "송금", "입금", "이체", "수수료", "보증금", "상환", "현금", "금리", "한도"],
          ["구속", "체포", "수사", "고소", "처벌", "압류", "범죄", "피의자", "불이익", "영장"],
          ["검찰", "검사", "수사관", "경찰", "금융감독원", "금감원", "은행", "지검", "사무관", "팀장"]]
KO_MAX = [5, 2, 5, 3, 2]


def prep_voice():
    d = pd.read_excel(os.path.join(P, "vishing", "arabic_scam_dataset_complete.xlsx"))
    y = d.label_binary.values.astype(int)
    cols = ["urgency_score", "sensitive_info_requests", "financial_pressure_score", "threat_score", "impersonation_score",
            "conversation_length", "word_count"]
    F = d[cols].values.astype(np.float32); s = split_idx((d.label_binary.astype(str) + "_" + d.dialect).values)
    mu, sd = F[s == 0].mean(0), F[s == 0].std(0) + 1e-6
    save("voice_ar", text=d.full_conversation.astype(str).values, y=y, feat=((F - mu) / sd).astype(np.float32), split=s,
         dialect=d.dialect.values)
    d = pd.read_csv(os.path.join(RAW, "korccvi", "KorCCVi_v2.csv"))
    tc = [c for c in d.columns if c.lower().startswith("transcript")][0]; lc = [c for c in d.columns if c.lower() == "label"][0]
    d = d.dropna(subset=[tc]); t = d[tc].astype(str).values; y = d[lc].values.astype(int)
    F = np.array([[min(sum(x.count(w) for w in lex), mx) for lex, mx in zip(KO_LEX, KO_MAX)] + [len(x), len(x.split())] for x in t],
                 dtype=np.float32)
    F[:, 5:] = np.log1p(F[:, 5:]); s = split_idx(y)
    mu, sd = F[s == 0].mean(0), F[s == 0].std(0) + 1e-6
    save("voice_ko", text=t, y=y, feat=((F - mu) / sd).astype(np.float32), split=s)


# ------------------------------------------------------------------ frozen encoders
def encode_frozen():
    import torch, sentencepiece as spm
    from transformers import AutoTokenizer, AutoModel
    from huggingface_hub import hf_hub_download
    dev = "cuda"
    # (1) ModernBERT mean-pooled URL embeddings (PhiUSIIL only: DATA1 ships no URL strings)
    f = os.path.join(OUT, "url2_mbert.npy")
    if not os.path.exists(f):
        tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
        m = AutoModel.from_pretrained("answerdotai/ModernBERT-base", torch_dtype=torch.float16).to(dev).eval()
        urls = np.load(os.path.join(OUT, "url2.npz"), allow_pickle=True)["text"]; out = np.zeros((len(urls), 768), np.float16)
        with torch.no_grad():
            for i in range(0, len(urls), 512):
                b = tok(list(urls[i:i + 512]), truncation=True, max_length=64, padding=True, return_tensors="pt").to(dev)
                h = m(**b).last_hidden_state.float(); a = b["attention_mask"].unsqueeze(-1).float()
                out[i:i + 512] = ((h * a).sum(1) / a.sum(1)).cpu().numpy()
                if i % 51200 == 0: print("mbert", i, flush=True)
        np.save(f, out); del m; torch.cuda.empty_cache()
    # (2) BERT layers 1-10 (frozen) for the voice corpora; layers 11-12 are trained later
    for name, repo in [("voice_ar", "aubmindlab/bert-base-arabertv2"), ("voice_ko", "monologg/kobert")]:
        f = os.path.join(OUT, name + "_h10.npy")
        if os.path.exists(f): continue
        texts = np.load(os.path.join(OUT, name + ".npz"), allow_pickle=True)["text"]; L = 256
        if name == "voice_ko":      # KoBERT: SentencePiece + vocab.txt read directly (no remote tokenizer code is executed)
            sp = spm.SentencePieceProcessor(model_file=hf_hub_download(repo, "tokenizer_78b3253a26.model"))
            vocab = {w.rstrip("\n"): i for i, w in enumerate(open(hf_hub_download(repo, "vocab.txt"), encoding="utf-8"))}
            unk, cls, sep, pad = vocab["[UNK]"], vocab["[CLS]"], vocab["[SEP]"], vocab["[PAD]"]
            def enc(batch):
                ids = [[cls] + [vocab.get(p, unk) for p in sp.encode_as_pieces(x)][:L - 2] + [sep] for x in batch]
                n = max(map(len, ids)); I = torch.full((len(ids), n), pad); A = torch.zeros((len(ids), n), dtype=torch.long)
                for k, v in enumerate(ids): I[k, :len(v)] = torch.tensor(v); A[k, :len(v)] = 1
                return {"input_ids": I.to(dev), "attention_mask": A.to(dev)}
        else:
            tok = AutoTokenizer.from_pretrained(repo)
            enc = lambda batch: {k: v.to(dev) for k, v in tok(list(batch), truncation=True, max_length=L, padding=True, return_tensors="pt").items()
                                 if k in ("input_ids", "attention_mask")}
        m = AutoModel.from_pretrained(repo, torch_dtype=torch.float16).to(dev).eval()
        H = np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(len(texts), L, 768)); M = np.zeros((len(texts), L), np.bool_)
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                b = enc(texts[i:i + 64]); hs = m(**b, output_hidden_states=True).hidden_states[10]
                n = hs.shape[1]; H[i:i + 64, :n] = hs.cpu().numpy(); M[i:i + 64, :n] = b["attention_mask"].bool().cpu().numpy()
                if i % 3200 == 0: print(name, i, flush=True)
        H.flush(); np.save(os.path.join(OUT, name + "_mask.npy"), M)
        torch.save({k: v.float() for k, v in m.state_dict().items() if k.startswith(("encoder.layer.10.", "encoder.layer.11."))},
                   os.path.join(OUT, name + "_top2.pt"))
        del m; torch.cuda.empty_cache()
    # (3) token ids for the from-scratch SMS / email transformers
    tokenize_text()


def tokenize_text():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    for name, L in [("sms_spam", 64), ("sms_phish", 64), ("email", 256)]:
        t = np.load(os.path.join(OUT, name + ".npz"), allow_pickle=True)["text"]
        b = tok(list(t), truncation=True, max_length=L, padding="max_length", return_tensors="np")
        np.save(os.path.join(OUT, name + "_ids.npy"), b["input_ids"].astype(np.int32))


if __name__ == "__main__":
    steps = sys.argv[1:] or ["sms", "url", "voice", "email", "enc"]
    for st in steps:
        {"sms": prep_sms, "url": prep_url, "voice": prep_voice, "email": prep_email, "enc": encode_frozen, "tok": tokenize_text}[st]()
