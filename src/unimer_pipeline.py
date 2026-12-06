"""
Pipeline UniMER (version Colab, texte seul) — MELD (anglais) et M3ED (chinois).

Reprend la pipeline du TP UniMER (contexte, LoRA sur un Gemma gelé, perte pondérée,
métriques accuracy / F1 pondéré / F1 macro) avec les données et réglages du projet
UniMER CPU (sous-ensemble aléatoire graine 42, 800 train / 200 test, k = 3,
LoRA r = 8 / alpha = 16 sur q,k,v,o, Gemma-3-270M-it, 3 graines),
et ajoute le pooling d'attention par prototypes de classe du papier.
"""
import json, math, os, random, subprocess, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

LABELS = ['neutral', 'anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
L2I = {l: i for i, l in enumerate(LABELS)}
M3ED_MAP = {'Neutral': 'neutral', 'Anger': 'anger', 'Disgust': 'disgust', 'Fear': 'fear',
            'Happy': 'joy', 'Sad': 'sadness', 'Surprise': 'surprise'}
# MELD ne fournit ni genre ni âge : on ne peut annoter que les 6 personnages principaux.
MELD_GENDER = {'Rachel': 'female', 'Monica': 'female', 'Phoebe': 'female',
               'Ross': 'male', 'Chandler': 'male', 'Joey': 'male'}

CFG = dict(
    model_name='google/gemma-3-270m-it',
    max_len=128, context_k=3, seed_subset=42,
    lora_r=8, lora_alpha=16, lora_dropout=0.05,
    epochs=3, batch_size=8, lr_lora=2e-4, lr_head=1e-3, weight_decay=0.01, warmup=0.1,
    beta=0.9999, smoothing=0.15, lambda_kl=0.02, proj_dim=64,
    out_dir='/content/drive/MyDrive/unimer_results',
)
LAST = {}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ----------------------------------------------------------------------------- données
def load_meld(split):
    url = f'https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/{split}_sent_emo.csv'
    df = pd.read_csv(url, encoding='utf-8')
    out = pd.DataFrame({
        'dialogue_id': split + '_' + df['Dialogue_ID'].astype(str),
        'utt_order': df['Utterance_ID'].astype(int),
        'speaker': df['Speaker'].astype(str),
        'text': df['Utterance'].astype(str).str.replace('\x92', "'").str.replace('\x97', '-'),
        'emotion': df['Emotion'].str.lower(),
    })
    out['gender'] = out['speaker'].map(MELD_GENDER).fillna('unknown')
    out['age'] = 'unknown'
    out['split'] = split
    return out


def load_m3ed(root='/content/RUCM3ED'):
    if not os.path.exists(os.path.join(root, 'annotation.json')):
        subprocess.run(f'git clone -q --depth 1 https://github.com/AIM3-RUC/RUCM3ED.git {root}',
                       shell=True, check=True)
    ann = json.load(open(os.path.join(root, 'annotation.json'), encoding='utf-8'))
    rd = lambda f: set(open(os.path.join(root, 'splitInfo', f)).read().split())
    tr, te = rd('movie_list_train.txt'), rd('movie_list_test.txt')
    rows = []
    for movie, dialogs in ann.items():
        split = 'train' if movie in tr else 'test' if movie in te else 'dev'
        for did, d in dialogs.items():
            for uid, u in d['Dialog'].items():
                si = d['SpeakerInfo'][u['Speaker']]
                rows.append(dict(dialogue_id=did, utt_order=int(uid.split('_')[-1]),
                                 speaker=si['Name'], text=u['Text'],
                                 emotion=M3ED_MAP[u['EmoAnnotation']['final_main_emo']],
                                 gender=si['Gender'], age=si['Age'], split=split))
    return pd.DataFrame(rows)


def load_dataset(name):
    """Renvoie (train_full, test_full) au format commun."""
    if name == 'meld':
        return load_meld('train'), load_meld('test')
    if name == 'm3ed':
        df = load_m3ed()
        return (df[df.split == 'train'].reset_index(drop=True),
                df[df.split == 'test'].reset_index(drop=True))
    raise ValueError(name)


def make_subset(df, n, seed=42):
    """Échantillon aléatoire à graine fixe ; garde le déséquilibre naturel. n=None -> tout."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def build_inputs(full, sub, k=3):
    """[CTX] k énoncés précédents du même dialogue [UTT] énoncé [SEP] (contexte pris dans le split complet)."""
    full = full.sort_values(['dialogue_id', 'utt_order']).reset_index(drop=True)
    pos = {(d, u): i for i, (d, u) in enumerate(zip(full.dialogue_id, full.utt_order))}
    texts = []
    for d, u, t in zip(sub.dialogue_id, sub.utt_order, sub.text):
        i = pos[(d, u)]
        ctx = [full.text[j] for j in range(max(0, i - k), i) if full.dialogue_id[j] == d]
        texts.append(f"[CTX] {' '.join(ctx) if ctx else 'none'} [UTT] {t} [SEP]")
    return texts


# ----------------------------------------------------------------------------- modèle
class MeanPooling(nn.Module):
    """Pooling du TP : moyenne des états cachés, padding ignoré."""
    def forward(self, H, mask):
        m = mask.unsqueeze(-1).float()
        return (H * m).sum(1) / m.sum(1).clamp(min=1), None


class SingleHeadAttentionPooling(nn.Module):
    """Référence : une seule tête d'attention partagée."""
    def __init__(self, d, proj_dim=64):
        super().__init__()
        self.W_h = nn.Linear(d, proj_dim)
        self.query = nn.Parameter(torch.randn(proj_dim) * 0.02)

    def forward(self, H, mask):
        e = torch.tanh(self.W_h(H)) @ self.query                       # (B,T)
        e = e.masked_fill(mask == 0, -1e4)
        a = F.softmax(e, dim=-1)
        return torch.einsum('bt,btd->bd', a, H), a.unsqueeze(1)


class PrototypeAttentionPooling(nn.Module):
    """UniMER (éq. 3-6) : une tête par classe, e_t^k = p_k^T tanh(W_h h_t + b_h),
    softmax sur les tokens, c_k = sum_t a_t^k h_t, concaténation des c_k puis MLP."""
    def __init__(self, d, K, proj_dim=64):
        super().__init__()
        self.W_h = nn.Linear(d, proj_dim)
        self.prototypes = nn.Parameter(torch.randn(K, proj_dim) * 0.02)
        self.mlp = nn.Sequential(nn.Linear(K * d, d), nn.GELU(), nn.Dropout(0.1))

    def forward(self, H, mask):
        e = torch.einsum('btp,kp->bkt', torch.tanh(self.W_h(H)), self.prototypes)  # (B,K,T)
        e = e.masked_fill(mask.unsqueeze(1) == 0, -1e4)
        a = F.softmax(e, dim=-1)
        c = torch.einsum('bkt,btd->bkd', a, H)                                     # (B,K,d)
        return self.mlp(c.flatten(1)), a


class EmotionClassifier(nn.Module):
    def __init__(self, backbone, d, K, pooling):
        super().__init__()
        self.backbone = backbone
        self.pool = {'mean': lambda: MeanPooling(),
                     'single': lambda: SingleHeadAttentionPooling(d, CFG['proj_dim']),
                     'prototype': lambda: PrototypeAttentionPooling(d, K, CFG['proj_dim'])}[pooling]()
        self.head = nn.Linear(d, K)

    def forward(self, input_ids, attention_mask):
        H = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        H = H.masked_fill(attention_mask.unsqueeze(-1) == 0, 0.0)  # sécurité : padding -> 0 (évite NaN*0)
        pooled, alpha = self.pool(H, attention_mask)
        return self.head(pooled), alpha


_TOK = {}
def get_tokenizer():
    from transformers import AutoTokenizer
    if 'tok' not in _TOK:
        tok = AutoTokenizer.from_pretrained(CFG['model_name'])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _TOK['tok'] = tok
    return _TOK['tok']


def load_backbone(lora=True):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(CFG['model_name'], torch_dtype=torch.float32,
                                  attn_implementation='eager')
    if hasattr(m, 'language_model') and hasattr(m.config, 'text_config'):
        hidden = m.config.text_config.hidden_size
    else:
        hidden = m.config.hidden_size
    if lora:
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=CFG['lora_r'], lora_alpha=CFG['lora_alpha'],
                                         lora_dropout=CFG['lora_dropout'], bias='none',
                                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
    else:
        for p in m.parameters():
            p.requires_grad = False
    return m.to(DEVICE), hidden


def count_params(m):
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return tr, sum(p.numel() for p in m.parameters())


def class_weights(y, K=len(LABELS), beta=None):
    """Nombre effectif d'exemples (Cui et al. 2019), normalisé à une moyenne de 1."""
    beta = CFG['beta'] if beta is None else beta
    n = np.bincount(y, minlength=K).astype(float)
    n = np.maximum(n, 1)
    w = (1 - beta) / (1 - beta ** n)
    return w / w.mean()


def unimer_loss_fn(weights):
    """Perte de l'article (éq. 7) : entropie croisée lissée, pondérée PAR EXEMPLE par le poids de sa classe,
    + lambda * KL(p || uniforme).
    CORRECTION : on n'utilise plus nn.CrossEntropyLoss(weight=..., label_smoothing=...) de PyTorch. Cette fonction
    multiplie aussi la partie « lissage » par les poids de TOUTES les classes, ce qui pousse chaque exemple,
    même neutre, vers les classes rares (fear, disgust) : c'était la cause de l'effondrement des variantes LoRA."""
    w_all = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    eps = CFG['smoothing']
    def f(logits, y):
        K = logits.size(-1)
        logp = F.log_softmax(logits, dim=-1)
        soft = torch.full_like(logp, eps / K)                      # cible lissée : eps / K partout...
        soft.scatter_(1, y.unsqueeze(1), 1 - eps + eps / K)        # ... et 1 - eps + eps / K sur la vraie classe
        per_ex = -(soft * logp).sum(-1)                            # entropie croisée lissée, par exemple
        w = w_all[y]                                               # poids de la classe de CHAQUE exemple
        ce = (w * per_ex).sum() / w.sum()
        kl = (logp.exp() * (logp + math.log(K))).sum(-1).mean()    # KL(p || uniforme)
        return ce + CFG['lambda_kl'] * kl
    return f


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _batches(texts, bs):
    tok = get_tokenizer()
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=CFG['max_len'],
                  return_tensors='pt')
        yield i, enc['input_ids'].to(DEVICE), enc['attention_mask'].to(DEVICE)


@torch.no_grad()
def predict(model, texts, bs=32):
    model.eval()
    probs = []
    for _, ids, m in _batches(texts, bs):
        logits, _ = model(ids, m)
        probs.append(F.softmax(logits.float(), -1).cpu().numpy())
    return np.vstack(probs)


@torch.no_grad()
def embed_frozen(backbone, texts, bs=32):
    backbone.eval()
    out = []
    for _, ids, m in _batches(texts, bs):
        H = backbone(input_ids=ids, attention_mask=m).last_hidden_state.float()
        H = H.masked_fill(m.unsqueeze(-1) == 0, 0.0)
        mm = m.unsqueeze(-1).float()
        out.append(((H * mm).sum(1) / mm.sum(1)).cpu().numpy())
    return np.vstack(out)


def train_model(train_texts, y_train, pooling, seed, verbose=True):
    set_seed(seed)
    backbone, d = load_backbone(lora=True)
    model = EmotionClassifier(backbone, d, len(LABELS), pooling).to(DEVICE)
    loss_fn = unimer_loss_fn(class_weights(y_train))
    lora_p = [p for p in model.backbone.parameters() if p.requires_grad]
    head_p = list(model.pool.parameters()) + list(model.head.parameters())
    opt = torch.optim.AdamW([{'params': lora_p, 'lr': CFG['lr_lora']},
                             {'params': head_p, 'lr': CFG['lr_head']}], weight_decay=CFG['weight_decay'])
    bs = CFG['batch_size']
    steps = CFG['epochs'] * math.ceil(len(train_texts) / bs)
    warm = int(CFG['warmup'] * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    y_all = torch.tensor(y_train)
    step, t0 = 0, time.time()
    for ep in range(CFG['epochs']):
        model.train()
        perm = np.random.permutation(len(train_texts))
        texts = [train_texts[i] for i in perm]
        ys = y_all[perm]
        tot = 0.0
        for i, ids, m in _batches(texts, bs):
            logits, _ = model(ids, m)
            loss = loss_fn(logits, ys[i:i + bs].to(DEVICE))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_p + head_p, 1.0)
            opt.step(); sched.step(); step += 1
            tot += loss.item()
        if verbose:
            print(f'    [{pooling} s{seed}] époque {ep + 1}/{CFG["epochs"]} perte={tot / math.ceil(len(texts) / bs):.3f} ({time.time() - t0:.0f}s)')
    return model


def metrics(y_true, y_pred):
    r = dict(accuracy=accuracy_score(y_true, y_pred),
             weighted_f1=f1_score(y_true, y_pred, average='weighted', zero_division=0),
             macro_f1=f1_score(y_true, y_pred, average='macro', labels=list(range(len(LABELS))), zero_division=0))
    per = f1_score(y_true, y_pred, average=None, labels=list(range(len(LABELS))), zero_division=0)
    r.update({f'f1_{l}': v for l, v in zip(LABELS, per)})
    return r


def bootstrap_ci(y_true, y_pred, metric='macro_f1', n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(metrics(y_true[idx], y_pred[idx])[metric])
    return np.percentile(vals, [2.5, 97.5])


def summarize(runs, keys=('dataset', 'variant', 'eval_set')):
    num = [c for c in runs.columns if c in ('accuracy', 'weighted_f1', 'macro_f1') or c.startswith('f1_')]
    g = runs.groupby(list(keys))[num]
    s = g.mean().add_suffix('_mean').join(g.std().add_suffix('_std')).join(g.size().rename('n_seeds'))
    return s.reset_index()


# ----------------------------------------------------------------------------- expériences
def run_dataset(dataset, n_train=800, n_test=200, seeds=(0, 1, 2),
                variants=('logreg_frozen', 'lora_mean', 'lora_single', 'lora_prototype'),
                eval_full_test=True, save_preds=True):
    """Pipeline complet sur un dataset. Renvoie (runs, predictions)."""
    os.makedirs(CFG['out_dir'], exist_ok=True)
    train_full, test_full = load_dataset(dataset)
    tr = make_subset(train_full, n_train, CFG['seed_subset'])
    te = make_subset(test_full, n_test, CFG['seed_subset'])
    print(f'== {dataset} : train {len(tr)}/{len(train_full)}  test {len(te)}/{len(test_full)}')
    print(tr.emotion.value_counts().to_string())
    X_tr = build_inputs(train_full, tr, CFG['context_k'])
    evals = {'subset_test': (te, build_inputs(test_full, te, CFG['context_k']))}
    if eval_full_test and n_test is not None and n_test < len(test_full):
        tf = test_full.reset_index(drop=True)
        evals['full_test'] = (tf, build_inputs(test_full, tf, CFG['context_k']))
    y_tr = tr.emotion.map(L2I).values
    runs, preds = [], []
    for variant in variants:
        for seed in seeds:
            t0 = time.time()
            if variant == 'logreg_frozen':
                if seed != seeds[0]:
                    continue  # déterministe : une seule exécution suffit
                bb, _ = load_backbone(lora=False)
                clf = LogisticRegression(max_iter=3000).fit(embed_frozen(bb, X_tr), y_tr)
                prob_fn = lambda X: clf.predict_proba(embed_frozen(bb, X))
            else:
                model = train_model(X_tr, y_tr, variant.replace('lora_', ''), seed)
                prob_fn = lambda X: predict(model, X)
            for ev, (df, X) in evals.items():
                P = prob_fn(X)
                if P.shape[1] != len(LABELS):  # logreg : classes absentes du train
                    full = np.zeros((len(P), len(LABELS))); full[:, clf.classes_] = P; P = full
                yt, yp = df.emotion.map(L2I).values, P.argmax(1)
                runs.append(dict(dataset=dataset, variant=variant, seed=seed, eval_set=ev,
                                 n_train=len(tr), n_eval=len(df), **metrics(yt, yp)))
                if save_preds:
                    pdf = df[['dialogue_id', 'utt_order', 'speaker', 'text', 'emotion', 'gender', 'age']].copy()
                    pdf['pred'] = [LABELS[i] for i in yp]
                    pdf['confidence'] = P.max(1)
                    for j, l in enumerate(LABELS):
                        pdf[f'p_{l}'] = P[:, j]
                    pdf.insert(0, 'eval_set', ev); pdf.insert(0, 'seed', seed); pdf.insert(0, 'variant', variant)
                    pdf.insert(0, 'dataset', dataset)
                    preds.append(pdf)
            for r in runs[-len(evals):]:
                print(f'  {variant:15s} seed={seed} [{r["eval_set"]:11s}] macroF1={r["macro_f1"]:.3f} wF1={r["weighted_f1"]:.3f} acc={r["accuracy"]:.3f} ({time.time() - t0:.0f}s)')
            if variant == 'lora_prototype':
                LAST[dataset] = (model, X_tr[:20])   # gardé pour regarder l'attention des têtes
            elif variant != 'logreg_frozen':
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    runs = pd.DataFrame(runs)
    preds = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    runs.to_csv(f"{CFG['out_dir']}/runs_{dataset}.csv", index=False)
    if save_preds:
        preds.to_csv(f"{CFG['out_dir']}/predictions_{dataset}.csv", index=False)
    return runs, preds


def group_metrics(preds, group_col, variant, eval_set='full_test', min_n=30):
    """Q4-a : un modèle global évalué séparément dans chaque groupe (moyenne sur graines + IC bootstrap)."""
    p = preds[(preds.variant == variant) & (preds.eval_set == eval_set) & (preds[group_col] != 'unknown')]
    rows = []
    for g, d in p.groupby(group_col):
        if d.seed.nunique() and len(d) / d.seed.nunique() < min_n:
            continue
        per_seed = [metrics(ds.emotion.map(L2I), ds.pred.map(L2I)) for _, ds in d.groupby('seed')]
        m = pd.DataFrame(per_seed).mean()
        d0 = d[d.seed == d.seed.min()]
        lo, hi = bootstrap_ci(d0.emotion.map(L2I).values, d0.pred.map(L2I).values)
        rows.append(dict(group_col=group_col, group=g, n=len(d0), accuracy=m.accuracy,
                         weighted_f1=m.weighted_f1, macro_f1=m.macro_f1,
                         macro_f1_seed0=metrics(d0.emotion.map(L2I), d0.pred.map(L2I))['macro_f1'],
                         macro_f1_seed0_ci95=f'[{lo:.3f}, {hi:.3f}]',
                         **{k: m[k] for k in m.index if k.startswith('f1_')}))
    return pd.DataFrame(rows)


def run_per_group(dataset, group_col, groups=None, n_train=700, seeds=(0, 1, 2),
                  pooling='prototype', min_test=50):
    """Q4-b : on applique le pipeline DANS chaque groupe (même taille d'entraînement n_train
    pour tous les groupes, pour ne pas confondre l'effet du groupe avec l'effet de la taille),
    puis on évalue chaque modèle sur le test de chaque groupe (matrice train-groupe x test-groupe)."""
    train_full, test_full = load_dataset(dataset)
    groups = groups or sorted(g for g in train_full[group_col].unique() if g != 'unknown')
    tests = {g: test_full[test_full[group_col] == g].reset_index(drop=True) for g in groups}
    tests = {g: d for g, d in tests.items() if len(d) >= min_test}
    Xte = {g: build_inputs(test_full, d, CFG['context_k']) for g, d in tests.items()}
    rows = []
    for gtr in groups + ['all']:
        pool = train_full if gtr == 'all' else train_full[train_full[group_col] == gtr]
        n = min(n_train, len(pool))
        tr = make_subset(pool, n, CFG['seed_subset'])
        X_tr, y_tr = build_inputs(train_full, tr, CFG['context_k']), tr.emotion.map(L2I).values
        print(f'== entraînement sur {group_col}={gtr} (n={n})')
        for seed in seeds:
            model = train_model(X_tr, y_tr, pooling, seed, verbose=False)
            for gte, d in tests.items():
                yp = predict(model, Xte[gte]).argmax(1)
                m = metrics(d.emotion.map(L2I).values, yp)
                rows.append(dict(dataset=dataset, group_col=group_col, train_group=gtr, test_group=gte,
                                 seed=seed, n_train=n, n_test=len(d), **m))
            print(f'   seed {seed} : ' + ' | '.join(f"{r['test_group']}={r['macro_f1']:.3f}" for r in rows[-len(tests):]))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(f"{CFG['out_dir']}/per_group_{dataset}_{group_col}.csv", index=False)
    return df


def attention_peek(model, texts, n=3, top=5):
    """Quels tokens chaque tête de classe regarde-t-elle ? (variante prototype)"""
    tok = get_tokenizer()
    model.eval()
    out = []
    with torch.no_grad():
        for t in texts[:n]:
            enc = tok([t], return_tensors='pt', truncation=True, max_length=CFG['max_len']).to(DEVICE)
            _, a = model(enc['input_ids'], enc['attention_mask'])
            toks = tok.convert_ids_to_tokens(enc['input_ids'][0])
            for k, l in enumerate(LABELS):
                idx = a[0, k].topk(min(top, a.shape[-1])).indices.tolist()
                out.append(dict(text=t[:80], head=l, top_tokens=' '.join(toks[i] for i in idx)))
    return pd.DataFrame(out)