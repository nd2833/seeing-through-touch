"""Simulation code for "Seeing Through Touch: A Lost Sense Can Keep Teaching a Learning Machine".

A synthetic world in which objects are sensed by vision (clean, linear) and touch (noisy, nonlinear).
Vision is lost permanently after Phase 1. The plasticity model passes an "imagined" visual input,
predicted from touch, through the intact vision pathway. Reference learners never have vision.

See README.md for the mapping between code and the manuscript.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)  # single thread keeps runs bit-for-bit reproducible

# World and network sizes
D, K, DV, DT, H = 8, 40, 32, 16, 64   # latent dims, classes, vision dims, touch dims, hidden units
S1, S2, BS = 2000, 2000, 128          # Phase 1 steps, Phase 2 steps, batch size
N_TRAIN, N_TEST = 30, 100             # samples per class (train / test)
WITHIN_SD, VISION_SD, SSL_NOISE = 0.35, 0.1, 0.3
CHECK = [0, 100, S2]                  # Phase 2 steps at which accuracy is recorded


# ---------------------------------------------------------------- world
def make_world(rng):
    centers = rng.normal(0, 1, (K, D))
    Wv = rng.normal(0, 1 / np.sqrt(D), (D, DV))
    Wt = rng.normal(0, 1 / np.sqrt(D), (D, DT))
    gains = rng.uniform(0.2, 1.0, D)
    return centers, Wv, Wt, gains


def sample(world, n_per, rng, sigma_t):
    centers, Wv, Wt, gains = world
    y = np.repeat(np.arange(K), n_per)
    z = centers[y] + rng.normal(0, WITHIN_SD, (len(y), D))
    V = z @ Wv + rng.normal(0, VISION_SD, (len(y), DV))
    T = np.tanh((z * gains) @ Wt * 1.5) + rng.normal(0, sigma_t, (len(y), DT))
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    return f(V), f(T), torch.tensor(y)


# ---------------------------------------------------------------- network
def mlp(i):
    return nn.Sequential(nn.Linear(i, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())


class Net(nn.Module):
    """Vision and touch encoders, a linear readout over both, and three linear heads.

    Pv:      touch representation -> predicted visual input ("imagined vision")
    dec:     touch representation -> clean touch (denoising; used by R-SSL only)
    adapter: touch -> vision-sized input, giving reference learners a second touch pathway
    """

    def __init__(self):
        super().__init__()
        self.encV, self.encT = mlp(DV), mlp(DT)
        self.Pv = nn.Linear(H, DV)
        self.dec = nn.Linear(H, DT)
        self.adapter = nn.Linear(DT, DV)
        self.head = nn.Linear(2 * H, K)

    def forward(self, V, T, mode):
        hT = self.encT(T)
        hV = {"both": lambda: self.encV(V),                       # vision available
              "none": lambda: torch.zeros_like(hT),               # vision slot silent
              "imagine": lambda: self.encV(self.Pv(hT)),          # imagined vision, intact pathway
              "realloc": lambda: self.encV(self.adapter(T))}[mode]()  # reference: 2nd touch pathway
        return self.head(torch.cat([hV, hT], 1)), hT


# ---------------------------------------------------------------- training
def _batch(n):
    return torch.randint(0, n, (BS,))


def train_phase(net, lab, unl, mode, steps, params, teacher=False, ssl=False, curve=None, test=None):
    """Adam on cross-entropy over the labeled set, plus optional auxiliary losses.

    teacher: touch predicts the visual input on all paired data (cross-modal prediction)
    ssl:     denoising of touch on all unlabeled touch data (R-SSL)
    """
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
    for s in range(steps + 1):
        if curve is not None and s in CHECK:
            curve[s] = accuracy(net, test, mode)
        if s == steps:
            break
        net.train()
        i = _batch(len(lab[2]))
        loss = F.cross_entropy(net(lab[0][i], lab[1][i], mode)[0], lab[2][i])
        if teacher:
            j = _batch(len(unl[1]))
            loss = loss + F.mse_loss(net.Pv(net.encT(unl[1][j])), unl[0][j])
        if ssl:
            j = _batch(len(unl[1]))
            Tn = unl[1][j] + SSL_NOISE * torch.randn_like(unl[1][j])
            loss = loss + F.mse_loss(net.dec(net.encT(Tn)), unl[1][j])
        opt.zero_grad(); loss.backward(); opt.step()


@torch.no_grad()
def accuracy(net, data, mode, mask=None):
    net.eval()
    ok = (net(data[0], data[1], mode)[0].argmax(1) == data[2]).float()
    return (ok[mask[data[2]]] if mask is not None else ok).mean().item()


def _clone(n):
    m = Net(); m.load_state_dict(n.state_dict()); return m


# ---------------------------------------------------------------- one seed
def run_seed(seed, labels_per_class, sigma_t):
    """Run every condition for one seed. Returns (final accuracies, Phase 2 learning curves)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    world = make_world(rng)
    pair = sample(world, N_TRAIN, rng, sigma_t)    # unlabeled paired vision+touch experience
    tonly = sample(world, N_TRAIN, rng, sigma_t)   # extra unlabeled touch (R-SSL only)
    test = sample(world, N_TEST, rng, sigma_t)
    idx = torch.cat([torch.where(pair[2] == k)[0][:labels_per_class] for k in range(K)])
    lab = (pair[0][idx], pair[1][idx], pair[2][idx])
    labT = (torch.zeros_like(lab[0]), lab[1], lab[2])   # labeled examples without vision
    allT = (None, torch.cat([pair[1], tonly[1]]))
    # "hard" classes: nearest other class center at or below the median distance
    c = world[0]; d = np.linalg.norm(c[:, None] - c[None], axis=2); np.fill_diagonal(d, np.inf)
    nd = d.min(1); hard = torch.tensor(nd <= np.median(nd))
    res, curves = {}, {}

    def ev(name, net, mode):
        res[name] = dict(all=accuracy(net, test, mode), hard=accuracy(net, test, mode, hard),
                         easy=accuracy(net, test, mode, ~hard))

    # Phase 1: vision and touch available
    tea = Net(); train_phase(tea, lab, pair, "both", S1, tea.parameters(), teacher=True)
    notea = Net(); train_phase(notea, lab, pair, "both", S1, notea.parameters())
    res["Upper bound (vision+touch)"] = dict(all=accuracy(tea, test, "both"), hard=0, easy=0)

    # Phase 2: vision lost
    n = _clone(tea); curves["Plasticity"] = {}
    train_phase(n, labT, None, "imagine", S2, n.parameters(), curve=curves["Plasticity"], test=test)
    ev("Plasticity (teacher + imagined vision)", n, "imagine")
    n = _clone(tea); curves["Teacher FT"] = {}
    train_phase(n, labT, None, "none", S2, list(n.encT.parameters()) + list(n.head.parameters()),
                curve=curves["Teacher FT"], test=test)
    ev("Teacher, touch fine-tune", n, "none")
    n = _clone(notea); curves["No teacher FT"] = {}
    train_phase(n, labT, None, "none", S2, list(n.encT.parameters()) + list(n.head.parameters()),
                curve=curves["No teacher FT"], test=test)
    ev("No teacher, touch fine-tune", n, "none")

    # References: never had vision; same parameters, same labels, same total steps
    n = Net(); train_phase(n, labT, allT, "realloc", S1 + S2, n.parameters(), ssl=True)
    ev("R-SSL (touch only + denoising)", n, "realloc")
    n = Net(); train_phase(n, labT, None, "realloc", S1 + S2, n.parameters())
    ev("R (touch only, supervised)", n, "realloc")
    return res, curves
