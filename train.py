"""Multi-channel phishing detection (mixture of KAN experts + cross-channel KAN attention): training and evaluation.

  python train.py expert <dataset>      standalone expert on one corpus
  python train.py unified <variant>     variant in {full, no_ccka, linear_gate, no_kan}
Outputs ($DATA_DIR/runs/<run>/): log.json (per-epoch curves), pred_<dataset>.npz, metrics.json
"""
import os, sys, json, math, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import accuracy_score, precision_recall_fscore_support as prf, matthews_corrcoef, roc_auc_score, balanced_accuracy_score

SEED = 42
ROOT = os.environ.get("DATA_DIR", "data"); C = os.path.join(ROOT, "cache"); DEV = "cuda"; CKPT = os.path.join(ROOT, "ckpt"); os.makedirs(CKPT, exist_ok=True)
DS = ["sms_phish", "sms_spam", "url1", "url2", "email", "voice_ar", "voice_ko"]
CH = {"sms_phish": 0, "sms_spam": 0, "url1": 1, "url2": 1, "email": 2, "voice_ar": 3, "voice_ko": 3}   # slot order: sms, url, email, voice
NCLS = {d: 2 for d in DS}; NCLS["sms_phish"] = 3
D = 256                                   # shared embedding size
MAX_EPOCHS, PATIENCE = 50, 10
USE_KAN = True
LR = float(os.environ.get("LR", 1e-3)); DROP = float(os.environ.get("DROP", 0.1)); URLW = int(os.environ.get("URLW", 256)); TAG = os.environ.get("TAG", "")
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ KAN layer (B-spline, grid 5, order 3)
class KANLinear(nn.Module):
    def __init__(self, i, o, grid=5, k=3):
        super().__init__()
        self.i, self.o, self.g, self.k = i, o, grid, k
        h = 2.0 / grid
        self.register_buffer("grid", (torch.arange(-k, grid + k + 1) * h - 1.0).expand(i, -1).contiguous())
        self.base = nn.Parameter(torch.empty(o, i)); self.spline = nn.Parameter(torch.empty(o, i, grid + k))
        nn.init.kaiming_uniform_(self.base, a=math.sqrt(5)); nn.init.normal_(self.spline, std=0.1 / math.sqrt(i))

    def bsplines_ref(self, x):                # Cox-de Boor recursion (reference; used only to check the closed form)
        x = x.unsqueeze(-1); g = self.grid.to(x.dtype)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for p in range(1, self.k + 1):
            b = (x - g[:, :-(p + 1)]) / (g[:, p:-1] - g[:, :-(p + 1)]) * b[..., :-1] + (g[:, p + 1:] - x) / (g[:, p + 1:] - g[:, 1:-p]) * b[..., 1:]
        return b

    def bsplines(self, x):                    # same cubic B-spline basis on the uniform grid, evaluated in closed form
        t = (x.float() + 1.0) * (self.g / 2.0); m = t.floor().clamp(0, self.g - 1); u = (t - m).clamp(0, 1); m = m.long()
        u2, u3 = u * u, u * u * u
        w = torch.stack([(1 - u) ** 3, 3 * u3 - 6 * u2 + 4, -3 * u3 + 3 * u2 + 3 * u + 1, u3], -1) / 6.0
        idx = m.unsqueeze(-1) + torch.arange(4, device=x.device)
        return torch.zeros(*x.shape, self.g + self.k, device=x.device, dtype=w.dtype).scatter_(-1, idx, w).to(x.dtype)

    def forward(self, x):
        sh = x.shape[:-1]; x = x.reshape(-1, self.i)
        y = F.linear(F.silu(x), self.base.to(x.dtype)) + F.linear(self.bsplines(torch.tanh(x)).flatten(1), self.spline.to(x.dtype).flatten(1))
        return y.reshape(*sh, self.o)


class MLPLinear(nn.Module):                  # "w/o KAN activations": fixed ReLU instead of learnable splines
    def __init__(self, i, o):
        super().__init__(); self.l = nn.Linear(i, o)

    def forward(self, x):
        return self.l(F.relu(x))


def K(i, o):
    return KANLinear(i, o) if USE_KAN else MLPLinear(i, o)


# ------------------------------------------------------------------ KAN-transformer
class Block(nn.Module):
    def __init__(self, d, heads, drop=None):
        super().__init__()
        drop = DROP if drop is None else drop
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.f1, self.f2 = K(d, d), K(d, d); self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d); self.dp = nn.Dropout(drop)

    def forward(self, x, mask):
        x = self.n1(x + self.dp(self.att(x, x, x, key_padding_mask=~mask, need_weights=False)[0]))
        ff = lambda t: self.f2(self.f1(t))
        return self.n2(x + self.dp(checkpoint(ff, x, use_reentrant=False) if self.training else ff(x)))


class TextExpert(nn.Module):                 # SMS (3 blocks, 256-d) and e-mail (4 blocks, 512-d) experts
    def __init__(self, d, layers, heads, L, nfeat, vocab=30522):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        pe = torch.zeros(L, d); pos = torch.arange(L).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div); self.register_buffer("pe", pe)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)]); self.feat = K(nfeat, 64); self.proj = K(d + 64, D)

    def forward(self, b):
        ids = b["ids"]; m = ids != 0; n = int(m.sum(1).max()); ids, m = ids[:, :n], m[:, :n]
        x = self.emb(ids) + self.pe[:n]
        for bl in self.blocks: x = bl(x, m)
        x = (x * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        return self.proj(torch.cat([x, self.feat(b["feat"])], -1))


class URLExpert(nn.Module):                  # frozen ModernBERT embedding (pre-computed) + KAN over engineered features
    def __init__(self):
        super().__init__()
        W = URLW; self.first = nn.ModuleDict({"url1": K(57, W), "url2": K(47, W)}); self.f2 = K(W, W)
        self.ctx = K(768, W); self.proj = K(2 * W, D)

    def forward(self, b):
        return self.proj(torch.cat([self.ctx(b["ctx"]), self.f2(self.first[b["ds"]](b["feat"]))], -1))


class BertTop(nn.Module):                    # one BERT-base encoder layer, parameter names mapped from the checkpoint
    def __init__(self, d=768, heads=12):
        super().__init__()
        self.h = heads; self.q, self.k, self.v, self.ao = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d, eps=1e-12); self.i = nn.Linear(d, 4 * d); self.o = nn.Linear(4 * d, d); self.ln2 = nn.LayerNorm(d, eps=1e-12); self.dp = nn.Dropout(0.1)

    def load(self, sd):
        mp = {"q": "attention.self.query", "k": "attention.self.key", "v": "attention.self.value", "ao": "attention.output.dense",
              "ln1": "attention.output.LayerNorm", "i": "intermediate.dense", "o": "output.dense", "ln2": "output.LayerNorm"}
        self.load_state_dict({f"{a}.{p}": sd[f"{b}.{p}"] for a, b in mp.items() for p in ("weight", "bias")})

    def forward(self, x, mask):
        B, L, d = x.shape; sp = lambda t: t.view(B, L, self.h, d // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(sp(self.q(x)), sp(self.k(x)), sp(self.v(x)), attn_mask=mask[:, None, None, :])
        x = self.ln1(x + self.dp(self.ao(a.transpose(1, 2).reshape(B, L, d))))
        return self.ln2(x + self.dp(self.o(F.gelu(self.i(x)))))


class VoiceExpert(nn.Module):                # BERT layers 11-12 fine-tuned on cached layer-10 states + KAN over risk indicators
    def __init__(self):
        super().__init__()
        self.top = nn.ModuleDict()
        for name in ["voice_ar", "voice_ko"]:
            sd = torch.load(os.path.join(C, name + "_top2.pt")); ls = nn.ModuleList([BertTop(), BertTop()])
            for j, k in enumerate(["encoder.layer.10.", "encoder.layer.11."]):
                ls[j].load({n[len(k):]: v for n, v in sd.items() if n.startswith(k)})
            self.top[name] = ls
        self.risk = K(7, 64); self.proj = K(768 + 64, D)

    def forward(self, b):
        h, m = b["h"], b["mask"]; n = int(m.sum(1).max()); h, m = h[:, :n], m[:, :n]
        for l in self.top[b["ds"]]: h = l(h, m)
        return self.proj(torch.cat([h[:, 0], self.risk(b["feat"])], -1))


def make_expert(ch):
    return [lambda: TextExpert(256, 3, 8, 64, 3), URLExpert, lambda: TextExpert(512, 4, 8, 256, 20), VoiceExpert][ch]()


# ------------------------------------------------------------------ models
class Standalone(nn.Module):
    def __init__(self, ds):
        super().__init__(); self.ds = ds; self.expert = make_expert(CH[ds]); self.head = nn.Linear(D, NCLS[ds])

    def forward(self, batch):
        return {self.ds: self.head(self.expert(batch[CH[self.ds]]))}, None


class Unified(nn.Module):
    """Four experts -> shared D -> KAN gate -> cross-channel KAN attention -> hierarchical heads."""
    def __init__(self, variant="full"):
        super().__init__()
        self.variant = variant; self.experts = nn.ModuleList([make_expert(c) for c in range(4)])
        self.norm = nn.ModuleList([nn.LayerNorm(D) for _ in range(4)])       # per-channel normalisation of the shared embeddings
        gi = 4 * D + 4
        self.gate = nn.Sequential(nn.Linear(gi, 128), nn.ReLU(), nn.Linear(128, 4)) if variant == "linear_gate" else nn.Sequential(K(gi, 128), K(128, 4))
        if variant != "no_ccka": self.q, self.k_, self.v = K(D, D), K(D, D), K(D, D)
        self.fuse = K(2 * D if variant != "no_ccka" else D, D)
        self.heads = nn.ModuleDict({d: nn.Linear(D, NCLS[d]) for d in DS})
        self.uni = nn.Linear(D, 2); self.sev = nn.Linear(D, 1)

    def forward(self, batch):
        """batch: {slot: tensors} for the available channels; all samples of a batch share the same channel set."""
        B = next(iter(batch.values()))["feat"].shape[0]; dev = next(iter(batch.values()))["feat"].device
        h = torch.zeros(B, 4, D, device=dev, dtype=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32); mask = torch.zeros(B, 4, device=dev, dtype=h.dtype)
        for c, b in batch.items(): h[:, c] = self.norm[c](self.experts[c](b).float()).to(h.dtype); mask[:, c] = 1
        s = self.gate(torch.cat([h.flatten(1), mask], 1)).float().masked_fill(mask == 0, -1e9)
        g = torch.softmax(s, -1).to(h.dtype)                                           # masked softmax, Eq. (3)
        hg = (g.unsqueeze(-1) * h).sum(1)
        out = {"gate": g}
        if self.variant != "no_ccka":
            q, k, v = self.q(h), self.k_(h), self.v(h)
            att = (q @ k.transpose(1, 2)) / math.sqrt(D)
            att = torch.softmax(att.float().masked_fill(mask[:, None, :] == 0, -1e9), -1).to(h.dtype)   # keys/values only from available channels
            hc = ((att @ v) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            z = self.fuse(torch.cat([hg, hc], -1)) + hg; out["att"] = att
        else:
            z = self.fuse(hg) + hg
        logits = {b["ds"]: self.heads[b["ds"]](z) for b in batch.values()}
        out["uni"], out["sev"] = self.uni(z), torch.sigmoid(self.sev(z)).squeeze(-1)
        return logits, out


# ------------------------------------------------------------------ data
class Corpus:
    def __init__(self, ds):
        self.ds = ds; z = np.load(os.path.join(C, ds + ".npz"), allow_pickle=True)
        self.y = torch.tensor(z["y"]).long().to(DEV); self.feat = torch.tensor(z["feat"]).float().to(DEV); self.split = z["split"]
        self.idx = {k: np.where(self.split == v)[0] for k, v in [("train", 0), ("val", 1), ("test", 2)]}
        if CH[ds] in (0, 2): self.ids = torch.tensor(np.load(os.path.join(C, ds + "_ids.npy"))).long().to(DEV)
        if ds == "url2": self.ctx = torch.tensor(np.load(os.path.join(C, "url2_mbert.npy"))).to(DEV)
        if CH[ds] == 3:
            self.h = torch.from_numpy(np.load(os.path.join(C, ds + "_h10.npy"))).to(DEV); self.mask = torch.tensor(np.load(os.path.join(C, ds + "_mask.npy"))).to(DEV)

    def get(self, i):
        i = torch.as_tensor(np.sort(np.asarray(i)), device=DEV); b = {"ds": self.ds, "feat": self.feat[i], "y": self.y[i]}
        c = CH[self.ds]
        if c in (0, 2): b["ids"] = self.ids[i]
        if c == 1: b["ctx"] = self.ctx[i].float() if self.ds == "url2" else torch.zeros(len(i), 768, device=DEV)  # DATA1 has no URL strings
        if c == 3: b["h"] = self.h[i]; b["mask"] = self.mask[i]
        return b


BS = {0: 128, 1: 2048, 2: 32, 3: 48}
EBS = {0: 256, 1: 2048, 2: 64, 3: 32}      # evaluation batch sizes (no effect on results; kept small so the run fits in 8 GB)


def binlab(ds, y):                           # unified phishing/legitimate label (SMS Phishing: smishing or spam vs ham)
    return (y > 0).long()


SCN = [("sms", "url"), ("sms", "email"), ("url", "email"), ("sms", "url", "voice")]
GROUP = {"sms": ["sms_phish", "sms_spam"], "url": ["url1", "url2"], "email": ["email"], "voice": ["voice_ar", "voice_ko"]}


def scenario(corp, split, rng, n):
    """Constructed multi-channel input (Protocol B): same-label samples of different corpora, one per channel."""
    combo = SCN[rng.randint(len(SCN))]; lab = rng.randint(2); batch = {}
    for g in combo:
        ds = GROUP[g][rng.randint(len(GROUP[g]))]; c = corp[ds]; pool = c.idx[split]
        yb = (c.y[pool] > 0).cpu().numpy(); cand = pool[yb == lab]
        if ds == "sms_phish" and lab == 1: cand = pool[(c.y[pool] == 1).cpu().numpy()]      # phishing scenarios use smishing, not spam
        batch[CH[ds]] = c.get(rng.choice(cand, n, replace=len(cand) < n))
    return batch, lab


def loss_fn(logits, out, batch, lab=None):
    l = 0.0
    for b in batch.values(): l = l + F.cross_entropy(logits[b["ds"]].float(), b["y"]) / len(batch)
    if out is not None:
        yb = torch.full_like(next(iter(batch.values()))["y"], lab) if lab is not None else binlab(None, next(iter(batch.values()))["y"])
        l = 0.5 * l + 1.0 * F.cross_entropy(out["uni"].float(), yb) + 0.1 * F.mse_loss(out["sev"].float(), yb.float())
        l = l + 0.01 * ((out["gate"].mean(0) - out["gate"].mean(0).detach().clamp_min(1e-6)) ** 2).sum()     # load-balancing term (zero for one channel)
    return l


@torch.no_grad()
def evaluate(model, corp, ds, split):
    model.eval(); c = corp[ds]; idx = c.idx[split]; P, L, n = [], 0.0, 0; t0 = time.time()
    idx = np.sort(idx); eb = EBS[CH[ds]]
    for i in range(0, len(idx), eb):
        b = c.get(idx[i:i + eb])
        with torch.autocast("cuda", dtype=torch.float16):
            lg, out = model({CH[ds]: b})
        lg = lg[ds].float(); L += F.cross_entropy(lg, b["y"], reduction="sum").item(); n += len(b["y"]); P.append(torch.softmax(lg, -1).cpu())
    P = torch.cat(P).numpy(); y = c.y[np.sort(idx)].cpu().numpy()
    return y, P, L / n, (time.time() - t0) / n * 1000


def metrics(y, P):
    p = P.argmax(1); avg = "binary" if P.shape[1] == 2 else "weighted"
    pr, rc, f1, _ = prf(y, p, average=avg, zero_division=0); wp, wr, wf, _ = prf(y, p, average="weighted", zero_division=0)
    mf = prf(y, p, average="macro", zero_division=0)[2]
    auc = roc_auc_score(y, P[:, 1]) if P.shape[1] == 2 else roc_auc_score(y, P, multi_class="ovr")
    cm = np.zeros((P.shape[1], P.shape[1]), int); np.add.at(cm, (y, p), 1)
    return {"n": int(len(y)), "acc": accuracy_score(y, p), "bal_acc": balanced_accuracy_score(y, p), "prec": pr, "rec": rc, "f1": f1,
            "w_prec": wp, "w_rec": wr, "w_f1": wf, "macro_f1": mf, "mcc": matthews_corrcoef(y, p), "auc": auc, "cm": cm.tolist()}


def run(mode, arg):
    global USE_KAN
    seed_all(); USE_KAN = arg != "no_kan"
    name = f"{mode}_{arg}{TAG}"; out_dir = os.path.join(ROOT, "runs", name); os.makedirs(out_dir, exist_ok=True)
    dsl = [arg] if mode == "expert" else DS
    corp = {d: Corpus(d) for d in dsl}
    model = (Standalone(arg) if mode == "expert" else Unified(arg)).to(DEV)
    is_text = (lambda n: not n.startswith("experts.1.")) if mode == "unified" else (lambda n: False)   # unified: 3e-4 everywhere except the URL expert (LR) and BERT layers (3e-5)
    bert = [p for n, p in model.named_parameters() if ".top." in n]; text = [p for n, p in model.named_parameters() if is_text(n) and ".top." not in n]
    rest = [p for n, p in model.named_parameters() if ".top." not in n and not is_text(n)]
    opt = torch.optim.AdamW([{"params": rest, "lr": LR}, {"params": bert, "lr": 3e-5}] + ([{"params": text, "lr": 3e-4}] if text else []), weight_decay=0.01)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rng = np.random.RandomState(SEED); scaler = torch.amp.GradScaler()

    def epoch_batches():
        bl = []
        for d in dsl:
            idx = rng.permutation(corp[d].idx["train"]); bs = BS[CH[d]]
            b_ = [(d, idx[i:i + bs]) for i in range(0, len(idx), bs)]
            if mode == "unified":                                  # small corpora are re-sampled so that each contributes at least 40 batches per epoch
                while len(b_) < 40: b_.append((d, rng.choice(corp[d].idx["train"], bs, replace=len(idx) < bs)))
            bl += b_
        if mode == "unified": bl += [("scn", None)] * max(50, len(bl) // 10)      # constructed multi-channel batches train the gate and CCKA
        rng.shuffle(bl); return bl

    steps = len(epoch_batches()) * MAX_EPOCHS; warm = int(0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    log, best, bad, t_start = [], 1e9, 0, time.time()
    # GPU memory trace: nvidia-smi sampled every second for the whole run, plus PyTorch peak allocation per epoch
    import subprocess
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu", "--format=csv,nounits", "-lms", "1000",
                            "-f", os.path.join(out_dir, "gpu_memory_trace.csv")])
    # hard cap: PyTorch may use at most 7.2 GB of the 8 GB card; anything more raises out-of-memory instead of spilling into shared system memory
    torch.cuda.set_per_process_memory_fraction(0.9, 0)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); tl, tn = 0.0, 0
        for d, idx in epoch_batches():
            if d == "scn": batch, lab = scenario(corp, "train", rng, 32)
            else: batch, lab = {CH[d]: corp[d].get(idx)}, None
            with torch.autocast("cuda", dtype=torch.float16):
                lg, out = model(batch)
            loss = loss_fn(lg, out, batch, lab)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); tn += 1
        row = {"epoch": ep, "train_loss": tl / tn, "time_s": time.time() - t_start,
               "peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20, "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20}
        torch.cuda.reset_peak_memory_stats()
        for d in dsl:
            y, P, vl, _ = evaluate(model, corp, d, "val"); row[d] = {"val_loss": vl, "val_acc": float((P.argmax(1) == y).mean())}
        row["eval_peak_alloc_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20; row["eval_peak_reserved_mb"] = torch.cuda.max_memory_reserved() / 2 ** 20
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        row["val_loss"] = float(np.mean([row[d]["val_loss"] for d in dsl])); log.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict)}),
              {d: round(row[d]["val_acc"], 4) for d in dsl}, flush=True)
        if row["val_loss"] < best - 1e-5: best, bad = row["val_loss"], 0; best_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    smi.terminate()
    model.load_state_dict(best_sd); torch.save(best_sd, os.path.join(CKPT, name + ".pt"))
    json.dump(log, open(os.path.join(out_dir, "log.json"), "w"))
    res = {"params": nparam, "epochs_run": len(log), "best_epoch": int(np.argmin([r["val_loss"] for r in log])) + 1, "lr": LR, "drop": DROP, "urlw": URLW,
           "best_val": {d: log[int(np.argmin([r["val_loss"] for r in log]))][d] for d in dsl}, "train_time_s": time.time() - t_start,
           "peak_alloc_mb": max(max(r["peak_alloc_mb"], r["eval_peak_alloc_mb"]) for r in log),
           "peak_reserved_mb": max(max(r["peak_reserved_mb"], r["eval_peak_reserved_mb"]) for r in log), "memory_cap_mb": 0.9 * torch.cuda.get_device_properties(0).total_memory / 2 ** 20,
           "gpu": torch.cuda.get_device_name(0), "gpu_total_mb": torch.cuda.get_device_properties(0).total_memory / 2 ** 20,
           "torch": torch.__version__, "cuda": torch.version.cuda}
    for d in dsl:
        y, P, _, ms = evaluate(model, corp, d, "test"); res[d] = metrics(y, P); res[d]["inf_ms"] = ms
        np.savez(os.path.join(out_dir, f"pred_{d}.npz"), y=y, prob=P)
        print(d, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[d].items()}, flush=True)
    if mode == "unified":
        res["params_by_part"] = {k: sum(p.numel() for p in m.parameters() if p.requires_grad) for k, m in
                                 [("sms", model.experts[0]), ("url", model.experts[1]), ("email", model.experts[2]), ("voice", model.experts[3]),
                                  ("gate", model.gate), ("fuse", model.fuse), ("heads", model.heads), ("uni_sev", nn.ModuleList([model.uni, model.sev]))]}
        if arg != "no_ccka": res["params_by_part"]["ccka_qkv"] = sum(p.numel() for m in (model.q, model.k_, model.v) for p in m.parameters())
    json.dump(res, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 3: MAX_EPOCHS = int(sys.argv[3])
    run(sys.argv[1], sys.argv[2])
