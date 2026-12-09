"""Builds Group8_WakingToOneWord.ipynb from the cells below (run: python build_notebook.py)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Group 8 · Waking to One Word
**AI Programming (CB2001103) · Final Group Project 8**

| ID | Name |
|---|---|
| 202600401 | LOPES JOANA (lead) |
| 202600406 | BERTHAT ALIX CECILE LUCIENNE LEONIE |
| 202555404 | Mutuma Isaac Gitonga |
| 202555457 | MAKSATOV BEKNAZAR |
| 202600402 | GAGNY JOSEPH FRANCOIS PAUL ANDRE MARIE |
| 202600407 | MACHIRANT RAFAEL SAMUEL |
| 202555337 | 서민수 |

**Question.** How reliably can a small model recognise ten spoken keywords, and how often does it fire on words it was never meant to respond to?

Runs top to bottom on a fresh Google Colab runtime (T4 GPU), including the data download. Every random choice uses seed 42.
Models, epochs and the decision threshold are chosen on the validation split; the test split is used once, in Section 8.
""")

md("## 1. Setup")
code(r"""
# soundfile reads the .wav files directly (the fallback the project page allows), so torchcodec is not needed.
# torchvision is only used for the stretch ResNet-18. Both are preinstalled on Colab.
%pip install -q soundfile torchvision
""")
code(r"""
import os, sys, time, copy, json, random, collections
import numpy as np, pandas as pd
import torch, torch.nn as nn
import torchaudio, torchvision, soundfile as sf
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torchaudio.datasets import SPEECHCOMMANDS

SEED = 42
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
set_seed()
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
print('device:', device, '| torch', torch.__version__, '| torchaudio', torchaudio.__version__, '| python', sys.version.split()[0])
os.makedirs('figs', exist_ok=True)
RESULTS = {}
""")

md("## 2. Data\nSpeech Commands v0.02, official `subset=` splits (already split by speaker).")
code(r"""
tr = SPEECHCOMMANDS('.', download=True, subset='training')
va = SPEECHCOMMANDS('.', subset='validation')
te = SPEECHCOMMANDS('.', subset='testing')

KEYWORDS = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
CLASSES = KEYWORDS + ['unknown']
UNK = len(KEYWORDS)          # class index 10
N = 16000                    # one second at 16 kHz

def load_split(ds):
    # Read every clip as int16, then pad (zeros at the end) or trim to exactly N samples.
    paths = list(ds._walker)
    words = np.array([os.path.basename(os.path.dirname(p)) for p in paths])
    speakers = np.array([os.path.basename(p).split('_')[0] for p in paths])
    def read(p):
        w, sr = sf.read(p, dtype='int16')
        assert sr == 16000 and w.ndim == 1
        return w
    with ThreadPoolExecutor(8) as ex:
        waves = list(ex.map(read, paths))
    lengths = np.array([len(w) for w in waves])
    X = np.zeros((len(waves), N), dtype=np.int16)
    for i, w in enumerate(waves):
        X[i, :min(len(w), N)] = w[:N]
    y = np.array([KEYWORDS.index(w) if w in KEYWORDS else UNK for w in words])
    return X, y, words, speakers, lengths

t0 = time.time()
data = {name: load_split(ds) for name, ds in [('train', tr), ('val', va), ('test', te)]}
print(f'loaded in {time.time() - t0:.0f}s')
""")
code(r"""
rows = []
for name, (X, y, words, spk, lengths) in data.items():
    rows.append({'split': name, 'clips': len(y), 'speakers': len(set(spk)), 'words': len(set(words)),
                 'shorter than 16000': int((lengths < N).sum()),
                 'share shorter (%)': round(100 * (lengths < N).mean(), 2),
                 'longer than 16000': int((lengths > N).sum()),
                 'unknown share (%)': round(100 * (y == UNK).mean(), 2)})
split_table = pd.DataFrame(rows).set_index('split')
display(split_table)
RESULTS['splits'] = split_table.reset_index().to_dict('records')

s = {k: set(v[3]) for k, v in data.items()}
print('speakers shared train/val:', len(s['train'] & s['val']), '| train/test:', len(s['train'] & s['test']), '| val/test:', len(s['val'] & s['test']))
print('total clips:', sum(len(v[1]) for v in data.values()))

counts = pd.DataFrame({k: pd.Series(v[1]).map(dict(enumerate(CLASSES))).value_counts() for k, v in data.items()}).loc[CLASSES]
display(counts.T)
UNKNOWN_WORDS = sorted(str(w) for w in set(data['train'][2]) - set(KEYWORDS))
print(len(UNKNOWN_WORDS), 'unknown words:', UNKNOWN_WORDS)
""")

md(r"""
## 3. Metrics
Both on the test set, decided before any results:
* **Keyword accuracy**: of the clips whose true label is one of the ten keywords, the share given the *correct keyword* (predicting *unknown* counts as wrong).
* **False-wake rate**: of the clips whose true label is *unknown*, the share given *any* keyword. For this product this is the number that decides whether it ships, because a device that wakes at random is worse than one that is slightly deaf.

Classes are imbalanced (~64% *unknown*), so plain accuracy is not used; per-class precision and recall are also reported.
""")
code(r"""
def kw_metrics(y_true, y_pred):
    kw = y_true != UNK
    return {'keyword_acc': float((y_pred[kw] == y_true[kw]).mean()),
            'false_wake': float((y_pred[~kw] != UNK).mean())}

def per_class_table(y_true, y_pred):
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=range(len(CLASSES)), zero_division=0)
    return pd.DataFrame({'precision': p, 'recall': r, 'f1': f, 'support': n}, index=CLASSES).round(3)
""")

md("## 4. Baseline 1: always predict the most common class")
code(r"""
Xtr_i16, ytr_np = data['train'][0], data['train'][1]
majority = int(np.bincount(ytr_np).argmax())
print('most common training class:', CLASSES[majority])
for split in ['val', 'test']:
    y = data[split][1]
    print(split, kw_metrics(y, np.full_like(y, majority)))
""")

md(r"""
## 5. Features
* **Raw waveform**: int16 → float in [-1, 1], then standardised with one mean and one std computed on the training split.
* **Log-mel spectrogram**: `torchaudio.transforms.MelSpectrogram` (40 mel bands, 30 ms window, 10 ms hop → 40 × 101) followed by `AmplitudeToDB` (top_db = 80), then standardised per mel band with statistics from the training split only.

Features are computed on the CPU so they are identical on every machine.
""")
code(r"""
Xt = {k: torch.from_numpy(v[0]) for k, v in data.items()}            # int16 waveforms
Y = {k: torch.from_numpy(v[1]).long() for k, v in data.items()}

# raw-waveform standardisation (training split only)
acc, acc2, n = 0.0, 0.0, 0
for i in range(0, len(Xt['train']), 4096):
    x = Xt['train'][i:i + 4096].double() / 32768
    acc += x.sum().item(); acc2 += (x ** 2).sum().item(); n += x.numel()
RAW_MEAN = acc / n
RAW_STD = (acc2 / n - RAW_MEAN ** 2) ** 0.5
print(f'raw mean {RAW_MEAN:.2e}  std {RAW_STD:.4f}')
prep_raw = lambda x: (x.float() / 32768 - RAW_MEAN) / RAW_STD

logmel = nn.Sequential(
    torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=480, win_length=480, hop_length=160, n_mels=40),
    torchaudio.transforms.AmplitudeToDB(stype='power', top_db=80))

def to_logmel(X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            out.append(logmel(X[i:i + 2048].float() / 32768))
    return torch.cat(out)

t0 = time.time()
M = {k: to_logmel(v) for k, v in Xt.items()}
MEL_MEAN = M['train'].mean(dim=(0, 2), keepdim=True)[0]                 # (40, 1), training split only
MEL_STD = M['train'].std(dim=(0, 2), keepdim=True)[0]
M = {k: (v - MEL_MEAN) / MEL_STD for k, v in M.items()}
print('log-mel shape', tuple(M['train'].shape[1:]), f'in {time.time() - t0:.0f}s')
prep_mel = lambda x: x
""")
code(r"""
# one example of each input, for the report
i = int(np.where(data['train'][2] == 'yes')[0][0])
fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
ax[0].plot(np.arange(N) / 16000, Xt['train'][i].numpy() / 32768, lw=0.5); ax[0].set_title('raw waveform: "yes" (16,000 numbers)'); ax[0].set_xlabel('seconds')
ax[1].imshow(M['train'][i].numpy(), origin='lower', aspect='auto', extent=[0, 1, 0, 40]); ax[1].set_title('log-mel spectrogram (40 x 101)'); ax[1].set_xlabel('seconds'); ax[1].set_ylabel('mel band')
plt.tight_layout(); plt.savefig('figs/inputs.png', dpi=150); plt.show()
""")

md(r"""
## 6. Training code
AdamW (lr 1e-3, weight decay 1e-4), batch 256, cosine learning-rate schedule, cross-entropy.
The epoch kept is the one with the lowest **validation** cross-entropy. The seed is reset before every model is built,
and the shuffling order comes from its own generator seeded with 42, so two runs differ only in what we change.
""")
code(r"""
class MLP(nn.Module):
    def __init__(self, d_in, hidden=256, n_out=len(CLASSES), p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(),
                                 nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(hidden, n_out))
    def forward(self, x):
        return self.net(x)

class SmallCNN(nn.Module):
    # four 3x3 conv blocks on the 40 x 101 log-mel "picture", global average pooling, one linear layer
    def __init__(self, n_out=len(CLASSES), widths=(32, 64, 128, 128), p=0.3):
        super().__init__()
        layers, c_in = [], 1
        for j, c in enumerate(widths):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            if j < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p), nn.Linear(c_in, n_out))
    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))

class ResNet18Unchanged(nn.Module):
    # standard torchvision ResNet-18 (random init); the 1-channel spectrogram is repeated to 3 channels
    def __init__(self, n_out=len(CLASSES)):
        super().__init__()
        self.net = torchvision.models.resnet18(weights=None, num_classes=n_out)
    def forward(self, x):
        return self.net(x.unsqueeze(1).repeat(1, 3, 1, 1))

n_params = lambda m: sum(p.numel() for p in m.parameters())

def spec_augment(x):
    # SpecAugment-style masking on the normalised log-mel batch (0 = band mean), training only:
    # one frequency mask of 0-6 bands and one time mask of 0-15 frames per clip
    B, F_, T_ = x.shape
    f = torch.randint(0, 7, (B, 1, 1)); f0 = (torch.rand(B, 1, 1) * (F_ - f + 1)).long()
    t = torch.randint(0, 16, (B, 1, 1)); t0 = (torch.rand(B, 1, 1) * (T_ - t + 1)).long()
    fr, tr_ = torch.arange(F_).view(1, F_, 1), torch.arange(T_).view(1, 1, T_)
    return x.masked_fill(((fr >= f0) & (fr < f0 + f)) | ((tr_ >= t0) & (tr_ < t0 + t)), 0.0)

@torch.no_grad()
def predict_proba(model, X, prep, bs=1024):
    model.eval()
    out = [torch.softmax(model(prep(X[i:i + bs]).to(device)), 1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()

def train_model(make_model, Xtr, ytr, Xva, yva, prep, epochs, class_weight=None, augment=None, bs=256, lr=1e-3, name=''):
    set_seed()
    model = make_model().to(device)
    gen = torch.Generator().manual_seed(SEED)
    steps = epochs * ((len(Xtr) + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    crit = nn.CrossEntropyLoss(weight=None if class_weight is None else class_weight.to(device))
    best_loss, best_state, hist = float('inf'), None, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tot, cnt = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = prep(Xtr[idx])
            if augment is not None:
                xb = augment(xb)
            xb, yb = xb.to(device), ytr[idx].to(device)
            loss = crit(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        p = predict_proba(model, Xva, prep)
        val_ce = float(-np.log(p[np.arange(len(yva)), yva.numpy()] + 1e-12).mean())   # plain CE, same for every run
        m = kw_metrics(yva.numpy(), p.argmax(1))
        hist.append({'epoch': ep, 'train_loss': tot / cnt, 'val_ce': val_ce, **{'val_' + k: v for k, v in m.items()}})
        if val_ce < best_loss:
            best_loss, best_state = val_ce, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    hist = pd.DataFrame(hist)
    best = hist.loc[hist.val_ce.idxmin()]
    print(f'{name}: {n_params(model):,} params | best epoch {int(best.epoch)}/{epochs} | val CE {best.val_ce:.3f} | '
          f'val keyword acc {best.val_keyword_acc:.3f} | val false-wake {best.val_false_wake:.3f} | {time.time() - t0:.0f}s')
    return model, hist
""")

md(r"""
## 7. Models
### 7.1 Baseline 2 and the controlled experiment: same MLP, raw waveform vs log-mel
Same architecture (two hidden layers of 256, dropout 0.2), optimiser, epochs (20), batch size and seed.
**Only the input representation changes.** (The first layer's input width necessarily follows the input: 16,000 vs 4,040.)
""")
code(r"""
EPOCHS_MLP = 20
mlp_raw, hist_mlp_raw = train_model(lambda: MLP(N), Xt['train'], Y['train'], Xt['val'], Y['val'], prep_raw, EPOCHS_MLP, name='MLP raw waveform')
mlp_mel, hist_mlp_mel = train_model(lambda: MLP(40 * 101), M['train'], Y['train'], M['val'], Y['val'], prep_mel, EPOCHS_MLP, name='MLP log-mel')
""")

md(r"""
### 7.2 Main model: small CNN on the log-mel spectrogram
**Class weights.** We train the main model *without* class weights and also train an identical copy *with* balanced weights
(the only change). Down-weighting *unknown* pushes the model towards firing on keywords, which is the expensive mistake here,
so we pick between the two on the validation split.
""")
code(r"""
EPOCHS_CNN = 30
cnn, hist_cnn = train_model(SmallCNN, M['train'], Y['train'], M['val'], Y['val'], prep_mel, EPOCHS_CNN, augment=spec_augment, name='SmallCNN')

counts_tr = torch.bincount(Y['train'], minlength=len(CLASSES)).float()
balanced = counts_tr.sum() / (len(CLASSES) * counts_tr)
print('balanced class weights:', dict(zip(CLASSES, balanced.numpy().round(2))))
cnn_w, hist_cnn_w = train_model(SmallCNN, M['train'], Y['train'], M['val'], Y['val'], prep_mel, EPOCHS_CNN, augment=spec_augment,
                                class_weight=balanced, name='SmallCNN + class weights')
""")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
for h, lab in [(hist_mlp_raw, 'MLP raw'), (hist_mlp_mel, 'MLP log-mel'), (hist_cnn, 'CNN'), (hist_cnn_w, 'CNN + weights')]:
    ax[0].plot(h.epoch, h.val_ce, label=lab); ax[1].plot(h.epoch, h.val_keyword_acc, label=lab); ax[2].plot(h.epoch, h.val_false_wake, label=lab)
for a, t in zip(ax, ['validation cross-entropy', 'validation keyword accuracy', 'validation false-wake rate']):
    a.set_title(t); a.set_xlabel('epoch')
ax[0].legend(); plt.tight_layout(); plt.savefig('figs/curves.png', dpi=150); plt.show()
""")

md(r"""
### 7.3 Operating threshold (validation only)
The device fires only if the top class is a keyword **and** its probability is at least τ; otherwise it stays asleep (*unknown*).
τ = 0 is the plain argmax. We choose τ on the **validation** split as the smallest value whose validation false-wake rate is at most **1%**.
""")
def_threshold = r"""
def decide(p, tau):
    pred = p.argmax(1)
    pred[(pred != UNK) & (p.max(1) < tau)] = UNK
    return pred

TARGET_FW = 0.01
TAUS = np.round(np.arange(0, 1.0, 0.01), 2)
yv = Y['val'].numpy()
P_val = {'SmallCNN': predict_proba(cnn, M['val'], prep_mel), 'SmallCNN + class weights': predict_proba(cnn_w, M['val'], prep_mel)}
curves, chosen = {}, {}
for name, p in P_val.items():
    curves[name] = pd.DataFrame([{'tau': t, **kw_metrics(yv, decide(p, t))} for t in TAUS])
    ok = curves[name][curves[name].false_wake <= TARGET_FW]
    chosen[name] = float(ok.tau.min()) if len(ok) else float(TAUS[-1])
    r = curves[name].set_index('tau').loc[chosen[name]]
    print(f'{name}: argmax val {kw_metrics(yv, p.argmax(1))} | tau={chosen[name]:.2f} -> val keyword acc {r.keyword_acc:.3f}, val false-wake {r.false_wake:.4f}')

fig, ax = plt.subplots(figsize=(5.5, 3.6))
for name, c in curves.items():
    ax.plot(100 * c.false_wake, 100 * c.keyword_acc, label=name)
    r = c.set_index('tau').loc[chosen[name]]; ax.scatter([100 * r.false_wake], [100 * r.keyword_acc], zorder=3)
ax.axvline(100 * TARGET_FW, ls='--', c='grey', lw=0.8)
ax.set_xlabel('validation false-wake rate (%)'); ax.set_ylabel('validation keyword accuracy (%)'); ax.set_xlim(0, 8); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('figs/tradeoff_val.png', dpi=150); plt.show()

# choose the shipped model on validation: higher validation keyword accuracy at the 1% false-wake operating point
val_at_tau = {n: curves[n].set_index('tau').loc[chosen[n]].keyword_acc for n in P_val}
SHIP = max(val_at_tau, key=val_at_tau.get)
TAU = chosen[SHIP]
ship_model = {'SmallCNN': cnn, 'SmallCNN + class weights': cnn_w}[SHIP]
print('shipped (chosen on validation):', SHIP, '| tau =', TAU)
"""
code(def_threshold)

md("## 8. Test set: touched once, here")
code(r"""
yt = Y['test'].numpy()
P_test = {
    'Majority (always unknown)': None,
    'MLP raw waveform': predict_proba(mlp_raw, Xt['test'], prep_raw),
    'MLP log-mel': predict_proba(mlp_mel, M['test'], prep_mel),
    'SmallCNN': predict_proba(cnn, M['test'], prep_mel),
    'SmallCNN + class weights': predict_proba(cnn_w, M['test'], prep_mel),
}
params = {'Majority (always unknown)': 0, 'MLP raw waveform': n_params(mlp_raw), 'MLP log-mel': n_params(mlp_mel),
          'SmallCNN': n_params(cnn), 'SmallCNN + class weights': n_params(cnn_w)}
rows = []
for name, p in P_test.items():
    pred = np.full_like(yt, majority) if p is None else p.argmax(1)
    rows.append({'model': name, 'decision': 'argmax', 'params': params[name], **kw_metrics(yt, pred)})
    if name in chosen:
        rows.append({'model': name, 'decision': f'tau={chosen[name]:.2f}', 'params': params[name], **kw_metrics(yt, decide(p, chosen[name]))})
test_table = pd.DataFrame(rows)
display(test_table.assign(keyword_acc=lambda d: (100 * d.keyword_acc).round(2), false_wake=lambda d: (100 * d.false_wake).round(2)))
RESULTS['test_table'] = test_table.to_dict('records')

ship_pred = decide(P_test[SHIP], TAU)
HEADLINE = kw_metrics(yt, ship_pred)
RESULTS['headline'] = {'model': SHIP, 'tau': TAU, **HEADLINE, 'params': n_params(ship_model)}
print(f'HEADLINE  {SHIP} (tau={TAU:.2f}, {n_params(ship_model):,} params): '
      f'keyword accuracy {100 * HEADLINE["keyword_acc"]:.2f}% | false-wake rate {100 * HEADLINE["false_wake"]:.2f}%')
""")
code(r"""
pc = per_class_table(yt, ship_pred)
display(pc)
RESULTS['per_class'] = pc.reset_index().rename(columns={'index': 'class'}).to_dict('records')
# controlled experiment, side by side
ce = test_table[test_table.model.isin(['MLP raw waveform', 'MLP log-mel'])][['model', 'keyword_acc', 'false_wake']]
display(ce)
""")

md("## 9. Error analysis (test split, shipped model and threshold)")
code(r"""
cm = confusion_matrix(yt, ship_pred, labels=range(len(CLASSES)))
fig, ax = plt.subplots(figsize=(6.5, 5.5))
cmn = cm / cm.sum(1, keepdims=True)
ax.imshow(cmn, cmap='Blues')
for a in range(len(CLASSES)):
    for b in range(len(CLASSES)):
        if cm[a, b]:
            ax.text(b, a, cm[a, b], ha='center', va='center', fontsize=7, color='white' if cmn[a, b] > 0.5 else 'black')
ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45); ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title('test confusion matrix (counts)')
plt.tight_layout(); plt.savefig('figs/confusion.png', dpi=150); plt.show()

# which keyword pairs are confused most (keyword -> other keyword)
pairs = [(CLASSES[a], CLASSES[b], int(cm[a, b])) for a in range(UNK) for b in range(UNK) if a != b and cm[a, b]]
pairs = pd.DataFrame(pairs, columns=['true', 'predicted', 'count']).sort_values('count', ascending=False).head(8)
display(pairs)
misses = pd.DataFrame({'keyword': KEYWORDS, 'test clips': cm[:UNK].sum(1), 'missed as unknown': cm[:UNK, UNK],
                       'wrong keyword': cm[:UNK, :UNK].sum(1) - np.diag(cm)[:UNK]})
misses['missed as unknown (%)'] = (100 * misses['missed as unknown'] / misses['test clips']).round(1)
display(misses)
RESULTS['confused_pairs'] = pairs.to_dict('records'); RESULTS['misses'] = misses.to_dict('records')
""")
code(r"""
# false wakes by the actual spoken word (the unknown class hides 25 different words)
w_test = data['test'][2]
unk = yt == UNK
fw = pd.DataFrame({'word': w_test[unk], 'fired': ship_pred[unk] != UNK, 'as': np.array(CLASSES)[ship_pred[unk]]})
by_word = fw.groupby('word').agg(clips=('fired', 'size'), false_wakes=('fired', 'sum'))
by_word['rate (%)'] = (100 * by_word.false_wakes / by_word.clips).round(2)
by_word['fired as'] = fw[fw.fired].groupby('word')['as'].agg(lambda s: ', '.join(f'{k} x{v}' for k, v in s.value_counts().items()))
by_word = by_word.sort_values('false_wakes', ascending=False)
display(by_word)
RESULTS['false_wake_by_word'] = by_word.reset_index().fillna('').to_dict('records')

# short clips vs full-length clips
L = data['test'][4]; kw = yt != UNK
short = pd.DataFrame([
    {'clips': 'shorter than 1 s', 'keyword clips': int((kw & (L < N)).sum()), 'keyword acc': float((ship_pred[kw & (L < N)] == yt[kw & (L < N)]).mean()),
     'unknown clips': int((~kw & (L < N)).sum()), 'false-wake': float((ship_pred[~kw & (L < N)] != UNK).mean())},
    {'clips': 'full 1 s', 'keyword clips': int((kw & (L >= N)).sum()), 'keyword acc': float((ship_pred[kw & (L >= N)] == yt[kw & (L >= N)]).mean()),
     'unknown clips': int((~kw & (L >= N)).sum()), 'false-wake': float((ship_pred[~kw & (L >= N)] != UNK).mean())}])
display(short)
RESULTS['short_vs_full'] = short.to_dict('records')

# how sure is the model when it is wrong? confidence of false wakes vs correct keyword detections (before thresholding)
p_ship = P_test[SHIP]
conf = pd.DataFrame({'group': ['correct keyword detections', 'false wakes at argmax'],
                     'median top probability': [float(np.median(p_ship.max(1)[kw & (p_ship.argmax(1) == yt)])),
                                                float(np.median(p_ship.max(1)[~kw & (p_ship.argmax(1) != UNK)]))]})
display(conf); RESULTS['confidence'] = conf.to_dict('records')
""")

md(r"""
## 10. Stretch
### 10.1 Does a standard image architecture work unchanged?
torchvision's ResNet-18 (random initialisation, not modified apart from the 11-way output), trained with exactly the CNN recipe.
Compared on validation; test reported once for the table.
""")
code(r"""
resnet, hist_resnet = train_model(ResNet18Unchanged, M['train'], Y['train'], M['val'], Y['val'], prep_mel, EPOCHS_CNN, augment=spec_augment, name='ResNet-18 unchanged')
p_rv = predict_proba(resnet, M['val'], prep_mel)
c_r = pd.DataFrame([{'tau': t, **kw_metrics(yv, decide(p_rv, t))} for t in TAUS])
ok = c_r[c_r.false_wake <= TARGET_FW]; tau_r = float(ok.tau.min()) if len(ok) else float(TAUS[-1])
p_rt = predict_proba(resnet, M['test'], prep_mel)
stretch_resnet = pd.DataFrame([
    {'model': SHIP, 'params': n_params(ship_model), 'tau (val)': TAU, **{'val_' + k: v for k, v in kw_metrics(yv, decide(P_val[SHIP], TAU)).items()}, **{'test_' + k: v for k, v in HEADLINE.items()}},
    {'model': 'ResNet-18 unchanged', 'params': n_params(resnet), 'tau (val)': tau_r, **{'val_' + k: v for k, v in kw_metrics(yv, decide(p_rv, tau_r)).items()}, **{'test_' + k: v for k, v in kw_metrics(yt, decide(p_rt, tau_r)).items()}},
    {'model': 'ResNet-18 unchanged (argmax)', 'params': n_params(resnet), 'tau (val)': 0.0, **{'val_' + k: v for k, v in kw_metrics(yv, p_rv.argmax(1)).items()}, **{'test_' + k: v for k, v in kw_metrics(yt, p_rt.argmax(1)).items()}}])
display(stretch_resnet); RESULTS['stretch_resnet'] = stretch_resnet.to_dict('records')
""")

md(r"""
### 10.2 A stricter false-wake test: five unknown words never seen in training
Five of the 25 unknown words are drawn at random (seed 42) and removed from the training **and** validation splits.
The same CNN recipe is retrained; on the test set we compare how often it fires on those five words with the model that did see them.
""")
code(r"""
HELD_OUT = sorted(random.Random(SEED).sample(UNKNOWN_WORDS, 5))
print('held-out words:', HELD_OUT)
keep_tr = ~np.isin(data['train'][2], HELD_OUT); keep_va = ~np.isin(data['val'][2], HELD_OUT)
print('training clips removed:', int((~keep_tr).sum()), '| validation clips removed:', int((~keep_va).sum()))
ktr, kva = torch.from_numpy(keep_tr), torch.from_numpy(keep_va)
cnn_ho, hist_ho = train_model(SmallCNN, M['train'][ktr], Y['train'][ktr], M['val'][kva], Y['val'][kva], prep_mel, EPOCHS_CNN,
                              augment=spec_augment, class_weight=balanced if SHIP.endswith('weights') else None, name='SmallCNN, 5 words held out')
p_hv = predict_proba(cnn_ho, M['val'][kva], prep_mel)
c_h = pd.DataFrame([{'tau': t, **kw_metrics(yv[keep_va], decide(p_hv, t))} for t in TAUS])
ok = c_h[c_h.false_wake <= TARGET_FW]; tau_h = float(ok.tau.min()) if len(ok) else float(TAUS[-1])
pred_ho = decide(predict_proba(cnn_ho, M['test'], prep_mel), tau_h)

ho_mask = np.isin(w_test, HELD_OUT); seen_unk = unk & ~ho_mask
rows = []
for name, pred in [(f'{SHIP} (saw all words), tau={TAU:.2f}', ship_pred), (f'SmallCNN, 5 words held out, tau={tau_h:.2f}', pred_ho)]:
    rows.append({'model': name, 'keyword acc': float((pred[~unk] == yt[~unk]).mean()),
                 'false-wake on the 5 held-out words': float((pred[ho_mask] != UNK).mean()),
                 'false-wake on the other 20 unknown words': float((pred[seen_unk] != UNK).mean()),
                 'held-out clips': int(ho_mask.sum())})
stretch_ho = pd.DataFrame(rows); display(stretch_ho)
per_ho = pd.DataFrame({'word': HELD_OUT,
                       'saw it: false-wake (%)': [round(100 * float((ship_pred[w_test == w] != UNK).mean()), 2) for w in HELD_OUT],
                       'held out: false-wake (%)': [round(100 * float((pred_ho[w_test == w] != UNK).mean()), 2) for w in HELD_OUT]})
display(per_ho)
RESULTS['stretch_heldout'] = {'words': HELD_OUT, 'table': stretch_ho.to_dict('records'), 'per_word': per_ho.to_dict('records')}
""")

md("## 11. Summary")
code(r"""
with open('results.json', 'w') as f:
    json.dump(RESULTS, f, indent=1, default=float)
print(f'HEADLINE  {SHIP} (tau={TAU:.2f}): keyword accuracy {100 * HEADLINE["keyword_acc"]:.2f}% | false-wake rate {100 * HEADLINE["false_wake"]:.2f}%')
print('device used:', device)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []}})
nbf.write(nb, 'Group8_WakingToOneWord.ipynb')
print('wrote', len(cells), 'cells')
