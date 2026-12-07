"""TabM-mini (k=24 multiplicative adapters, shared MLP) on the k10 encodings, piecewise-linear-ish extra inputs; 10 folds + refit, 2 seeds."""
import re
s = open("mlp_k10.py").read()
i, j = s.index("class Net"), s.index("def pred(")
net = '''K = 24
class Net(nn.Module):
    def __init__(s, nf):
        super().__init__(); s.emb = nn.ModuleList([nn.Embedding(int(c), EMB) for c in card]); d = nf + EMB * len(card)
        s.r = nn.Parameter(torch.sign(torch.randn(K, d)) * 1.0); s.mlp = nn.Sequential(nn.Linear(d, H), nn.SiLU(), nn.Dropout(DR), nn.Linear(H, H), nn.SiLU(), nn.Dropout(DR))
        s.w, s.b = nn.Parameter(torch.randn(K, H) * .02), nn.Parameter(torch.zeros(K)); s.lin = nn.Linear(d, 1)
    def forward(s, x, c):
        z = torch.cat([x] + [e(c[:, i]) for i, e in enumerate(s.emb)], 1); h = s.mlp(z[:, None, :] * s.r)
        o = (h * s.w).sum(-1) + s.b + s.lin(z)
        return o if s.training else torch.logit(torch.sigmoid(o).mean(1).clamp(1e-7, 1 - 1e-7))
'''
s = s[:i] + net + s[j:]
s = s.replace("SEEDS, EP, BS, LR, WD, H, DR, EMB = 4, 4, 1024, 1e-3, 1e-3, 128, .3, 4", "SEEDS, EP, BS, LR, WD, H, DR, EMB = 1, 4, 1024, 1.5e-3, 2e-3, 160, .3, 4")
s = s.replace("lf(m(xa[b], ca[b]), ya[b]).backward()", "o_ = m(xa[b], ca[b]); lf(o_, ya[b][:, None].expand_as(o_)).backward()").replace("range(0, len(x), 65536)", "range(0, len(x), 16384)").replace("i:i + 65536", "i:i + 16384").replace("mlp_k10.npz", "tabm_k10.npz")
exec(compile(s, "tabm", "exec"))
