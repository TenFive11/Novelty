"""
NoveltyEngine v9.1 — 2026-03-08
Observer-Driven Holographic Consciousness System

Faithful transcription of the v9.1 source (adversarial-board revision).
No physics constants, thresholds, or module equations were changed.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg
from scipy.optimize import linprog
import hashlib, math, time, copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Optional
from collections import deque
import threading
from concurrent.futures import ThreadPoolExecutor
import ripser
import warnings; warnings.filterwarnings('ignore')

@dataclass
class UniversalConstants:
    alpha: float = 1/137.035999206
    phi:   float = (1 + math.sqrt(5)) / 2
    hbar:  float = 1.0; c: float = 1.0; k_B: float = 1.0
    planck_length: float = 1.616e-35; planck_time: float = 5.391e-44
    e: float = math.e; pi: float = math.pi

C = UniversalConstants()

class RNG:
    def __init__(self, seed=None): self.rng = np.random.default_rng(seed)
    def spawn(self):
        child = RNG.__new__(RNG)
        child.rng = np.random.default_rng(self.rng.integers(0, 2**31))
        return child
    def choice(self, *a, **kw): return self.rng.choice(*a, **kw)
    def randn(self, *s): return self.rng.standard_normal(s if s else (1,)).squeeze()
    def uniform(self, *a, **kw): return self.rng.uniform(*a, **kw)
    def rand(self): return float(self.rng.random())
    def randint(self, lo, hi): return int(self.rng.integers(lo, hi))
    def randn_c(self, n): return self.rng.standard_normal(n)+1j*self.rng.standard_normal(n)
    def randn2d(self, r, c): return self.rng.standard_normal((r, c))
    def integers(self, lo, hi, n): return self.rng.integers(lo, hi, n)

@dataclass
class ModuleState:
    data: Dict[str, Any] = field(default_factory=dict)
    rng:  Optional[RNG]  = None

@dataclass
class EngineState:
    psi:        np.ndarray
    time:       float
    validators: int
    g_mu_nu:    np.ndarray
    metadata:   Dict[str, Any] = field(default_factory=dict)

@dataclass
class StateDelta:
    psi_delta:            Optional[np.ndarray]  = None
    metric_delta:         Optional[np.ndarray]  = None
    logs:                 List[str]             = field(default_factory=list)
    add_entangled_pairs:  List[Tuple[int,int]]  = field(default_factory=list)
    add_blocks:           List[Dict]            = field(default_factory=list)
    increase_thermo_cost: float                 = 0.0
    collapse_occurred:    bool                  = False
    collapsed_psi:        Optional[np.ndarray]  = None
    is_unitary:           bool                  = False

class ModuleInterface:
    STATELESS:        bool = False
    HAS_MODULE_STATE: bool = False
    def process(self, state: EngineState) -> StateDelta:
        raise NotImplementedError
    def init_module_state(self, rng: RNG) -> ModuleState:
        return ModuleState(rng=rng.spawn())
    def process_stateful(self, engine_state: EngineState,
                         ms: ModuleState) -> Tuple[StateDelta, ModuleState]:
        raise NotImplementedError

def aggregate_deltas(state: EngineState, deltas: List[StateDelta],
                     recovery_rng: Optional[RNG] = None) -> EngineState:
    psi = state.psi.copy(); metric = state.g_mu_nu.copy()
    logs, entangled, blocks = [], [], []; thermo = 0.0; collapse = None
    for d in deltas:
        if d.is_unitary and d.psi_delta is not None and not d.collapse_occurred:
            n = min(len(psi), len(d.psi_delta)); psi[:n] += d.psi_delta[:n]
            nm = np.linalg.norm(psi)
            if nm > 1e-30: psi /= nm
        logs.extend(d.logs); entangled.extend(d.add_entangled_pairs)
        blocks.extend(d.add_blocks); thermo += d.increase_thermo_cost
        if d.collapse_occurred and d.collapsed_psi is not None: collapse = d.collapsed_psi
        if d.metric_delta is not None and d.metric_delta.shape == metric.shape:
            metric += d.metric_delta
    acc = np.zeros_like(psi, dtype=complex)
    for d in deltas:
        if not d.is_unitary and d.psi_delta is not None and not d.collapse_occurred:
            n = min(len(psi), len(d.psi_delta)); acc[:n] += d.psi_delta[:n]
    psi += 0.1 * acc
    if not np.all(np.isfinite(psi)): psi = np.zeros_like(psi); psi[0] = 1.0
    nm = np.linalg.norm(psi)
    if nm < 1e-30: psi[0] = 1.0; nm = 1.0
    psi /= nm
    if collapse is not None:
        cn = np.linalg.norm(collapse); c = collapse / cn if cn > 1e-30 else psi
        alpha = 0.7
        if recovery_rng is not None:
            fresh = recovery_rng.randn_c(len(psi)); fresh /= np.linalg.norm(fresh)
        else:
            fresh = np.zeros_like(psi, dtype=complex); fresh[0] = 1.0
        blended = alpha * c + (1.0 - alpha) * fresh
        nm2 = np.linalg.norm(blended)
        psi = blended / nm2 if nm2 > 1e-30 else c
    metric = 0.5 * (metric + metric.T)
    if not np.all(np.isfinite(metric)): metric = np.eye(4); metric[0, 0] = -1.0
    metric[0, 0] = min(metric[0, 0], -0.01)
    ns = EngineState(psi=psi, time=state.time + 0.01, validators=state.validators,
                     g_mu_nu=metric, metadata=state.metadata.copy())
    ns.metadata.update({'logs': logs, 'entangled_to_add': entangled, 'blocks_to_add': blocks,
                        'thermo_increment': thermo, 'collapse_occurred': collapse is not None})
    return ns

def _copy_module_state(ms: ModuleState) -> ModuleState:
    new_data = {}
    for k, v in ms.data.items():
        if isinstance(v, np.ndarray):  new_data[k] = v.copy()
        elif isinstance(v, deque):     new_data[k] = deque(list(v), maxlen=v.maxlen)
        else: new_data[k] = copy.copy(v) if not isinstance(v, (int, float, str, bool, type(None))) else v
    return ModuleState(data=new_data, rng=ms.rng)

class ParallelModuleRunner:
    def __init__(self, max_workers: int = 8):
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._timings: Dict[str, deque] = {}
    def run(self, modules, state, module_states):
        results: Dict[int, Tuple[StateDelta, Optional[ModuleState]]] = {}
        futs: Dict = {}
        for i, m in enumerate(modules):
            mid = m.__class__.__name__; ms = module_states.get(mid)
            if m.STATELESS:
                if m.HAS_MODULE_STATE:
                    snap = _copy_module_state(ms) if ms else ModuleState()
                    futs[self._pool.submit(self._sf, m, state, snap)] = i
                else:
                    futs[self._pool.submit(self._sl, m, state)] = i
            else:
                t0 = time.perf_counter()
                if m.HAS_MODULE_STATE:
                    snap = _copy_module_state(ms) if ms else ModuleState()
                    delta, new_ms = self._sf(m, state, snap); results[i] = (delta, new_ms)
                else:
                    delta = self._sl(m, state); results[i] = (delta, None)
                self._rec(mid, time.perf_counter() - t0)
        for fut, i in futs.items():
            mid = modules[i].__class__.__name__
            try:
                t0 = time.perf_counter(); r = fut.result(timeout=2.0)
                results[i] = r if isinstance(r, tuple) else (r, None)
                self._rec(mid, time.perf_counter() - t0)
            except Exception as e:
                results[i] = (StateDelta(logs=[f"{mid} ERR:{e}"]), None)
        new_ms = dict(module_states)
        for i, m in enumerate(modules):
            _, ms_new = results.get(i, (StateDelta(), None))
            if ms_new is not None: new_ms[m.__class__.__name__] = ms_new
        return [results[i][0] for i in range(len(modules))], new_ms
    @staticmethod
    def _sf(m, state, ms):
        try: return m.process_stateful(state, ms)
        except Exception as e: return StateDelta(logs=[f"{m.__class__.__name__} ERR:{e}"]), ms
    @staticmethod
    def _sl(m, state):
        try: return m.process(state)
        except Exception as e: return StateDelta(logs=[f"{m.__class__.__name__} ERR:{e}"])
    def _rec(self, name, t):
        if name not in self._timings: self._timings[name] = deque(maxlen=200)
        self._timings[name].append(t)
    def shutdown(self): self._pool.shutdown(wait=False)
    def timing_report(self): return {k: float(np.mean(v)) * 1000 for k, v in self._timings.items() if v}

def _deep_equal(a, b) -> bool:
    if type(a) != type(b): return False
    if isinstance(a, np.ndarray): return bool(np.array_equal(a, b))
    if isinstance(a, deque): return list(a) == list(b)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b): return False
        return all(_deep_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()): return False
        return all(_deep_equal(a[k], b[k]) for k in a)
    try:
        eq = (a == b)
        if isinstance(eq, np.ndarray): return bool(np.all(eq))
        return bool(eq)
    except Exception: return False

def detect_stateful_declared_stateless(engine, verbose=True):
    offenders = []
    safe_state = copy.deepcopy(engine.state)
    ms_dict = getattr(engine, 'module_states', {})
    for m in engine.modules:
        if not getattr(m, 'STATELESS', False): continue
        mid = m.__class__.__name__
        before = {k: copy.deepcopy(v) for k, v in m.__dict__.items()}
        try:
            if m.HAS_MODULE_STATE:
                ms = copy.deepcopy(ms_dict.get(mid, ModuleState()))
                _ = m.process_stateful(copy.deepcopy(safe_state), ms)
            else:
                _ = m.process(copy.deepcopy(safe_state))
        except Exception as e:
            offenders.append((mid, [f"raised:{e}"])); continue
        after = {k: v for k, v in m.__dict__.items()}
        mutated = [k for k in set(before) | set(after)
                   if k not in before or k not in after
                   or not _deep_equal(before[k], after[k])]
        if mutated: offenders.append((mid, mutated))
    if verbose:
        if offenders:
            print(f"STATELESS violations ({len(offenders)}):")
            for n, f in offenders: print(f"  {n}: {f}")
        else:
            print("detect_stateful_declared_stateless: PASS — zero violations.")
    return offenders

def compute_phi_iit(psi, da=4, db=4):
    """IIT proxy: vN entropy of reduced density matrix. Ceiling = ln(da)."""
    n = da * db; v = psi[:n].astype(complex); nm = np.linalg.norm(v)
    if nm < 1e-30: return 0.0
    v /= nm; M = v.reshape(da, db); rho_A = M @ M.conj().T
    ev = np.real(np.linalg.eigvalsh(rho_A)); ev = ev[ev > 1e-15]
    return float(-np.sum(ev * np.log(ev)))

def compute_betti_persistent(psi, n_pts=16, inf_thresh=0.8):
    n = min(n_pts, len(psi)); amps = np.abs(psi[:n]).astype(float)
    pts = np.column_stack([np.linspace(0, 1, n), amps / (amps.max() + 1e-12)])
    dgms = ripser.ripser(pts, maxdim=2)['dgms']
    def cp(dgm):
        if not len(dgm): return 0
        b, d = dgm[:, 0], dgm[:, 1]; fin = np.isfinite(d)
        max_d = d[fin].max() if fin.any() else 1.0
        lt = np.where(fin, d - b, max_d * 1.5 - b)
        return int(np.sum(lt > inf_thresh * (max_d - b.min() + 1e-12)))
    return {'b0': max(0, cp(dgms[0]) if len(dgms) > 0 else n),
            'b1': max(0, cp(dgms[1]) if len(dgms) > 1 else 0),
            'b2': max(0, cp(dgms[2]) if len(dgms) > 2 else 0),
            'total_persistence': sum(float(np.sum(d[:, 1][np.isfinite(d[:, 1])] -
                d[:, 0][np.isfinite(d[:, 1])])) for d in dgms if len(d) > 0)}

def compute_ricci_christoffel(g_history, dt):
    if len(g_history) < 3: return 0.0
    g0, g1, g2 = g_history[-3], g_history[-2], g_history[-1]
    eta = np.diag([-1., 1., 1., 1.]); h0, h1, h2 = g0 - eta, g1 - eta, g2 - eta
    h_ddot = (h2 - 2 * h1 + h0) / (dt ** 2)
    h_bar_ddot = h_ddot - 0.5 * eta * np.trace(eta @ h_ddot)
    R_lin = float(np.real(np.trace(eta @ h_bar_ddot)))
    def a(g): return (abs(float(g[1, 1])) * abs(float(g[2, 2])) * abs(float(g[3, 3]))) ** (1 / 6)
    a0, a1, a2 = a(g0), a(g1), a(g2)
    if a1 < 1e-12: return R_lin
    return R_lin + 6.0 * ((a2 - 2 * a1 + a0) / dt ** 2 / a1 + ((a2 - a0) / (2 * dt) / a1) ** 2)

class ConsciousnessOracle(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = True
    def __init__(self):
        self.attractor_E = np.array([0., C.alpha, 2*C.alpha, C.pi*C.alpha,
                                     C.e*C.alpha, math.sqrt(2)*C.alpha, C.alpha/C.phi, 1.0])
        self.w_c = np.array([0.1, 0.3, 0.7, 0.9, 0.8, 0.6, 0.95, 1.0])
    def init_module_state(self, rng):
        return ModuleState(data={'step_count': 0}, rng=rng.spawn())
    def _H(self, n, t):
        H = np.diag(self.attractor_E[:n]).astype(complex)
        for i in range(n):
            for j in range(i + 1, n):
                ph = 2*C.pi*(i*C.phi + j/C.phi) + C.alpha*t; w = (self.w_c[i] + self.w_c[j]) / 2
                H[i, j] = H[j, i] = C.alpha * w * math.exp(-abs(i - j) / 3) * np.exp(1j * ph)
        return H
    def process_stateful(self, state, ms):
        n = 8; sc = ms.data['step_count']
        H = self._H(n, sc); U = scipy.linalg.expm(-1j * H * 0.05)
        delta = np.zeros_like(state.psi, dtype=complex); delta[:n] = U @ state.psi[:n] - state.psi[:n]
        new_ms = ModuleState(data={'step_count': sc + 1}, rng=ms.rng)
        return StateDelta(psi_delta=delta, is_unitary=True, logs=[f"Oracle:t={sc}"]), new_ms

class MonoidModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = True
    def init_module_state(self, rng): return ModuleState(data={'count': 0}, rng=rng.spawn())
    def process_stateful(self, state, ms):
        c = ms.data['count']; new_ms = ModuleState(data={'count': c + 1}, rng=ms.rng)
        return StateDelta(psi_delta=1e-4 * (c + 1) * state.psi, logs=["Monoid"]), new_ms

class VirtualObserverModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = True
    def init_module_state(self, rng): return ModuleState(rng=rng.spawn())
    def process_stateful(self, state, ms):
        r = ms.rng.randn(len(state.psi)).astype(complex) * 0.01
        return StateDelta(psi_delta=1e-5 * r, logs=["VirtualObs"]), ms

class QuantumErrorCorrection(ModuleInterface):
    """CSS [[7,1,3]] Steane code. [BUG-3 FIX] fidelity_trace maxlen=100 (rolling)."""
    STATELESS = True; HAS_MODULE_STATE = True
    H_CHECK = np.array([[1,0,1,0,1,0,1],[0,1,1,0,0,1,1],[0,0,0,1,1,1,1]], dtype=int)
    SYNDROME_TABLE = {(0,0,0): -1, (1,0,0): 0, (0,1,0): 1, (1,1,0): 2,
                      (0,0,1): 3, (1,0,1): 4, (0,1,1): 5, (1,1,1): 6}
    def __init__(self, error_rate=0.05):
        self.error_rate = error_rate; self._logical_zero = self._build_lz()
    def _build_lz(self):
        v = np.zeros(128, dtype=complex)
        for i in range(128):
            bits = np.array([(i >> j) & 1 for j in range(7)], dtype=int)
            if np.all((self.H_CHECK @ bits) % 2 == 0): v[i] = 1.
        nm = np.linalg.norm(v); return v / nm if nm > 1e-12 else v
    def init_module_state(self, rng):
        return ModuleState(data={'fidelity_trace': deque(maxlen=100), 'corrections': 0, 'errors': 0},
                           rng=rng.spawn())
    def process_stateful(self, state, ms):
        n7 = min(128, len(state.psi)); psi_7 = state.psi[:n7].copy()
        nm = np.linalg.norm(psi_7)
        if nm < 1e-12: return StateDelta(logs=["QEC:zero"]), ms
        psi_7 /= nm; errs = 0
        for qubit in range(7):
            if ms.rng.rand() < self.error_rate:
                errs += 1; psi_new = np.zeros_like(psi_7)
                for idx in range(n7):
                    j = idx ^ (1 << qubit)
                    if j < n7: psi_new[j] += psi_7[idx]
                psi_7 = psi_new
        probs = np.abs(psi_7) ** 2; ps = probs.sum()
        if ps > 1e-12: probs /= ps
        synd = []
        for row in self.H_CHECK:
            par = sum(probs[i] * (1 - 2 * int(sum(row * np.array([(i >> j) & 1 for j in range(7)])) % 2))
                      for i in range(n7))
            synd.append(1 if par < 0 else 0)
        ep = self.SYNDROME_TABLE.get(tuple(synd), -1); corr = 0
        if ep >= 0:
            corr = 1; psi_c = np.zeros_like(psi_7)
            for idx in range(n7):
                j = idx ^ (1 << ep)
                if j < n7: psi_c[j] += psi_7[idx]
            psi_7 = psi_c
        nm2 = np.linalg.norm(psi_7)
        if nm2 > 1e-12: psi_7 /= nm2
        fid = float(abs(np.vdot(self._logical_zero[:n7], psi_7[:n7])) ** 2)
        nd = dict(ms.data)
        nd['fidelity_trace'] = deque(list(ms.data['fidelity_trace']) + [fid], maxlen=100)
        nd['corrections'] = ms.data['corrections'] + corr; nd['errors'] = ms.data['errors'] + errs
        new_ms = ModuleState(data=nd, rng=ms.rng)
        delta = np.zeros_like(state.psi, dtype=complex)
        delta[:n7] = 0.05 * (psi_7 - state.psi[:n7])
        return StateDelta(psi_delta=delta, logs=[f"QEC:fid={fid:.4f} ep={ep}"]), new_ms

class SpikingNeuralAttention(ModuleInterface):
    """LIF N=64 spiking attention. All membrane/spike state in ModuleState."""
    STATELESS = True; HAS_MODULE_STATE = True
    def __init__(self, n_neurons=64, tau_m=20.0):
        self.n = n_neurons; self.tau_m = tau_m
        self.v_rest = -70.; self.theta = -55.; self.v_reset = -75.; self.t_ref = 3
    def init_module_state(self, rng):
        r = rng.spawn(); W = r.randn2d(self.n, self.n) * 0.1; np.fill_diagonal(W, 0)
        W = W - np.diag(W.sum(axis=1))
        return ModuleState(data={'_V': np.full(self.n, self.v_rest), '_ref': np.zeros(self.n, dtype=int),
                                  '_hist': deque(maxlen=50), '_weights': np.ones(self.n) / self.n, '_W': W}, rng=r)
    def process_stateful(self, state, ms):
        d = ms.data; V = d['_V'].copy(); ref = d['_ref'].copy()
        hist = deque(list(d['_hist']), maxlen=50); W = d['_W']
        n = min(self.n, len(state.psi)); I = np.abs(state.psi[:n]) ** 2
        I = I / (I.max() + 1e-12) * 10.; I_full = np.zeros(self.n); I_full[:n] = I
        spike_sum = np.zeros(self.n)
        for _ in range(5):
            dV = (-(V - self.v_rest) + I_full * 15.) * (1. / self.tau_m); V += dV
            if hist: V += W @ np.asarray(hist[-1], dtype=float) * 0.5
            V[ref > 0] = self.v_reset; ref = np.maximum(0, ref - 1)
            sp = (V >= self.theta).astype(float); V[sp > 0] = self.v_reset; ref[sp > 0] = self.t_ref
            hist.append(sp); spike_sum += sp
        rates = spike_sum / 5.; rates_n = rates / (rates.sum() + 1e-12)
        attn = rates_n[:n] / (rates_n[:n].max() + 1e-12)
        delta = np.zeros_like(state.psi, dtype=complex)
        delta[:n] = 1e-3 * (attn - 1.) * state.psi[:n]
        entropy = float(-np.sum(rates_n[rates_n > 0] * np.log(rates_n[rates_n > 0] + 1e-12)))
        new_ms = ModuleState(data={'_V': V, '_ref': ref, '_hist': hist, '_weights': rates_n, '_W': W}, rng=ms.rng)
        return StateDelta(psi_delta=delta, logs=[f"SpikeAttn:H={entropy:.3f}"]), new_ms

class TwistorModule(ModuleInterface):
    """SL(2,C) exact twistor. Pauli matrices are class-level (immutable)."""
    STATELESS = True; HAS_MODULE_STATE = False
    _PAULI = (np.eye(2, dtype=complex),
              np.array([[0, 1], [1, 0]], dtype=complex),
              np.array([[0, -1j], [1j, 0]], dtype=complex),
              np.diag([1, -1]).astype(complex))
    def process(self, state):
        p = np.real(state.psi[:4]) if len(state.psi) >= 4 else np.array([0.1, 0.2, 0.3, 1.0])
        nm = np.linalg.norm(p) + 1e-12
        pi = np.array([complex(p[0]/nm + 1j*p[1]/nm), complex(p[2]/nm + 1j*p[3]/nm)])
        pi /= (np.linalg.norm(pi) + 1e-12)
        t, x, y, z = float(p[3]), float(p[0]), float(p[1]), float(p[2]); s = self._PAULI
        xAA = (1/math.sqrt(2)) * (t*s[0] + x*s[1] + y*s[2] + z*s[3])
        omega = 1j * xAA @ pi; inner = complex(np.dot(omega, np.conj(pi)))
        theta = 1e-4 * float(np.real(inner)) / max(1., abs(inner))
        n = min(4, len(state.psi)); delta = np.zeros_like(state.psi, dtype=complex)
        delta[:n] = state.psi[:n] * (np.exp(1j * theta) - 1.)
        return StateDelta(psi_delta=delta, logs=[f"Twistor:Z·W={float(np.real(inner)):.4f}"])

class HolographicPlugin(ModuleInterface):
    """AdS/CFT bulk-boundary K-matrix operator."""
    STATELESS = True; HAS_MODULE_STATE = False
    def __init__(self, d=3, m2=4.0, L=1.0):
        Delta = 0.5*(d + math.sqrt(d*d + 4*m2*L*L)); self._n = 16
        self._x = np.linspace(-1, 1, 16); K = np.zeros((16, 16))
        for i in range(16):
            for j in range(16):
                d2 = (self._x[i] - self._x[j])**2 + 1e-12
                K[i, j] = (1/(math.pi**(d/2))) * (0.1**Delta) / max((0.01 + d2)**Delta, 1e-12)
        rs = K.sum(axis=1, keepdims=True); self._K = K / np.where(rs > 1e-12, rs, 1.)
    def process(self, state):
        n = min(16, len(state.psi)); pn = state.psi[:n]; diff = self._K[:n, :n] @ pn - pn
        delta = np.zeros_like(state.psi, dtype=complex); delta[:n] = 1e-4 * diff
        return StateDelta(psi_delta=delta, logs=[f"Holographic:{np.linalg.norm(diff):.4f}"])

class SpectralTripleModule(ModuleInterface):
    """Connes LP spectral distance (HiGHS solver)."""
    STATELESS = True; HAS_MODULE_STATE = False
    def __init__(self):
        s = [np.eye(2, dtype=complex), np.array([[0,1],[1,0]], dtype=complex),
             np.array([[0,-1j],[1j,0]], dtype=complex), np.diag([1,-1]).astype(complex)]
        D = np.block([[s[0]+s[3], s[1]-1j*s[2]], [s[1]+1j*s[2], s[0]-s[3]]]).astype(complex)
        self._D = (D + D.conj().T) / 2; self._U = scipy.linalg.expm(1j * self._D * 0.001)
        self._D_lp = np.real(self._D)
    def _connes_lp(self, pa, pb):
        n = 4; diff = np.real(pa[:n] - pb[:n]); A_ub = []; b_ub = []
        for i in range(n):
            for j in range(i + 1, n):
                dij = abs(self._D_lp[i, j])
                if dij > 1e-8:
                    row = np.zeros(n); row[i] = 1; row[j] = -1
                    A_ub.append(row); b_ub.append(1./dij)
                    A_ub.append(-row); b_ub.append(1./dij)
        if not A_ub: return float(np.linalg.norm(diff))
        try:
            res = linprog(-diff, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                          bounds=[(-10, 10)]*n, method='highs', options={'disp': False})
            return float(-res.fun) if res.success else float(np.linalg.norm(diff))
        except Exception:
            return float(np.linalg.norm(diff))
    def process(self, state):
        n = min(4, len(state.psi)); v = np.zeros(4, dtype=complex); v[:n] = state.psi[:n]
        ev = self._U @ v; diff = ev - v; delta = np.zeros_like(state.psi, dtype=complex)
        delta[:4] = 1e-4 * diff
        return StateDelta(psi_delta=delta, logs=[f"SpectralTriple:cd={self._connes_lp(v, ev):.5f}"])

class FractalModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = False
    def _mand(self, c, it=100):
        z = 0+0j
        for i in range(it):
            if abs(z) > 2.: return 1 - i/it
            z = z*z + c
        return 0.95 if abs(z) < 1.5 else 0.85
    def process(self, state):
        v = float(np.sum(np.abs(state.psi)**2))
        s = self._mand(complex((math.log10(v+1)+0.01)/10, 0.001*math.sin(v)))
        return StateDelta(psi_delta=1e-6*s*np.ones_like(state.psi, dtype=complex), logs=[f"Fractal:{s:.4f}"])

class SatoshiModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = False
    def process(self, state):
        phi = float(state.metadata.get('last_phi', 0.))
        phase = (2*C.pi*phi*C.alpha) % (2*C.pi)
        delta = np.zeros_like(state.psi, dtype=complex)
        delta[:8] = 1e-5 * state.psi[:8] * (np.exp(1j*phase) - 1.)
        return StateDelta(psi_delta=delta, logs=[f"Satoshi:φ={phase:.4f}"])

class ScaleCouplingModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = False
    def process(self, state): return StateDelta(logs=["ScaleCoupling"])

class CoalitionsModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = False
    def process(self, state): return StateDelta(logs=["Coalitions"])

class SoftHairModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = False
    def process(self, state): return StateDelta(logs=["SoftHair"])

class MeasurementHorizonModule(ModuleInterface):
    STATELESS = True; HAS_MODULE_STATE = False
    def process(self, state): return StateDelta(logs=["MeasHorizon"])

class OrchOR(ModuleInterface):
    """
    [v9.0-A] Dynamic rate = base_rate * (1 + log1p(ent_pairs / validators))
    [v9.1 BUG-1 FIX] Refractory period: after collapse, OrchOR suppressed
    for ref_period steps to allow Hamiltonian recovery of phi.
    """
    STATELESS = False
    def __init__(self, rng, base_rate=0.005, ref_period=50):
        self.rng = rng; self.base_rate = base_rate
        self.ref_period = ref_period; self._ref_counter = 0
    def process(self, state):
        if self._ref_counter > 0:
            self._ref_counter -= 1
            ent_total = int(state.metadata.get('last_entangled', 0))
            rate = self.base_rate * (1.0 + math.log1p(ent_total / max(1, state.validators)))
            return StateDelta(logs=[f"OrchOR:REF({self._ref_counter}) rate={rate:.5f}"])
        ent_total = int(state.metadata.get('last_entangled', 0))
        rate = self.base_rate * (1.0 + math.log1p(ent_total / max(1, state.validators)))
        if self.rng.rand() < rate:
            p = np.abs(state.psi)**2; s = p.sum()
            if s > 0:
                p /= s; idx = self.rng.choice(len(p), p=p)
                c = np.zeros_like(state.psi); c[idx] = 1.
                self._ref_counter = self.ref_period
                return StateDelta(collapse_occurred=True, collapsed_psi=c,
                                  logs=[f"OrchOR:C rate={rate:.5f} ref={self.ref_period}"])
        return StateDelta(logs=[f"OrchOR:S rate={rate:.5f}"])

class SublimationModule(ModuleInterface):
    STATELESS = False
    def __init__(self):
        self.phases = ['material', 'energy_beings', 'pure_information', 'cosmic_consciousness']
        self.thr = {'energy_beings': {'phi': 0.8, 'ent': 2000},
                    'pure_information': {'phi': 1.1, 'ent': 5000},
                    'cosmic_consciousness': {'phi': 1.3, 'ent': 8000}}
        self.current = 'material'
    def process(self, state):
        phi = state.metadata.get('last_phi', 0.); ent = state.metadata.get('last_entangled', 0)
        idx = self.phases.index(self.current)
        if idx < len(self.phases) - 1:
            t = self.thr.get(self.phases[idx + 1], {})
            if phi > t.get('phi', 1e99) and ent > t.get('ent', 1e99):
                self.current = self.phases[idx + 1]
        return StateDelta(logs=[f"Sublim:{self.current}"])

class ManyWorldsModule(ModuleInterface):
    STATELESS = False
    def __init__(self, rng): self.rng = rng; self.branches = {}; self.counter = 0
    def process(self, state):
        if self.rng.rand() < 0.01:
            self.branches[f'b{self.counter}'] = (state.psi[:8].copy(), self.counter)
            self.counter += 1
            return StateDelta(logs=[f"MWI:b={self.counter}"])
        return StateDelta()

class PoENetworkModule(ModuleInterface):
    STATELESS = False
    def __init__(self, n, rng):
        self.n = n; self.rng = rng; self.pairs = set(); self.cap = min(200000, n*(n-1)//2)
    def process(self, state):
        adds = []
        for _ in range(5):
            i = self.rng.randint(0, self.n); j = self.rng.randint(0, self.n)
            if i != j and len(self.pairs) < self.cap:
                p = (min(i, j), max(i, j)); adds.append(p); self.pairs.add(p)
        return StateDelta(add_entangled_pairs=adds, logs=[f"PoE:{len(self.pairs)}"])

class LindbladModule(ModuleInterface):
    """GKSL: dρ/dt = -i[H,ρ] + γ Σ(LρL† - ½{L†L,ρ})"""
    STATELESS = False
    def __init__(self, dim, rng):
        self.dim = dim; H = rng.randn2d(dim, dim) + 1j*rng.randn2d(dim, dim)
        self.H = (H + H.conj().T) / 2
        self.Ls = [np.zeros((dim, dim), dtype=complex) for _ in range(dim)]
        for i in range(dim - 1): self.Ls[i][i, i+1] = 1.
        self.rho = np.eye(dim, dtype=complex) / dim; self.gamma = 0.5
    def purity(self): return float(np.real(np.trace(self.rho @ self.rho)))
    def von_neumann(self):
        ev = np.linalg.eigvalsh(self.rho); ev = ev[ev > 1e-12]
        return float(-np.sum(ev * np.log(ev)))
    def process(self, state):
        drho = -1j * (self.H @ self.rho - self.rho @ self.H)
        for L in self.Ls:
            Ld = L.conj().T
            drho += self.gamma * (L @ self.rho @ Ld - 0.5 * (Ld @ L @ self.rho + self.rho @ Ld @ L))
        self.rho += drho * 0.01; self.rho /= np.trace(self.rho)
        ev, ec = np.linalg.eigh(self.rho); ev = np.maximum(ev, 0)
        self.rho = ec @ np.diag(ev) @ ec.conj().T
        return StateDelta(logs=[f"Lindblad:pur={self.purity():.4f}"])

class BlockchainModule(ModuleInterface):
    STATELESS = False
    def __init__(self, rng): self.rng = rng; self.chain = []; self.diff = 12; self.max_a = 50000
    def process(self, state):
        if self.rng.rand() < 0.05:
            phi = float(state.metadata.get('last_phi', 0.))
            if phi > 0.01:
                prev = self.chain[-1]['hash'] if self.chain else 'genesis'
                target = 2**(512 - self.diff)
                for nonce in range(self.max_a):
                    h = hashlib.sha3_512(f"{phi:.12f}|{state.time:.12f}|{nonce}|{prev}".encode()).hexdigest()
                    if int(h, 16) < target:
                        self.chain.append({'hash': h, 'phi': phi, 'nonce': nonce})
                        return StateDelta(add_blocks=[{'hash': h, 'phi': phi}], logs=[f"Block:n={nonce}"])
        return StateDelta()

class ChainComplexModule(ModuleInterface):
    """Persistent homology (Ripser). Cached every 3 steps."""
    STATELESS = False
    def __init__(self):
        self._cache = {'b0': 0, 'b1': 0, 'b2': 0, 'total_persistence': 0.}; self._n = 0
    def process(self, state):
        self._n += 1
        if self._n % 3 == 1: self._cache = compute_betti_persistent(state.psi, n_pts=16)
        c = self._cache
        return StateDelta(logs=[f"Betti:β₀={c['b0']}β₁={c['b1']}β₂={c['b2']}"])
    @property
    def emergence_indices(self): return self._cache

class HomologicalModule(ModuleInterface):
    STATELESS = False
    def __init__(self, cc): self.cc = cc
    def process(self, state):
        c = self.cc.emergence_indices
        return StateDelta(logs=[f"Homological:pers={c['total_persistence']:.3f}"])

class InfoStorageModule(ModuleInterface):
    STATELESS = False
    def __init__(self, n): self.stored = {}
    def process(self, state):
        oid = f"a{int(state.time*1000) % 100000}"
        self.stored[oid] = state.psi[:min(50, len(state.psi))].copy()
        if len(self.stored) > 500: del self.stored[next(iter(self.stored))]
        return StateDelta(logs=[f"InfoStore:{oid}"])

class BayesianEpistemicAgents(ModuleInterface):
    STATELESS = False
    def __init__(self, n_agents=50, phi_threshold=0.5, rng=None):
        self.n = n_agents; self.threshold = phi_threshold; self.rng = rng or RNG()
        self.a0 = 1. + self.rng.rng.exponential(1., n_agents)
        self.b0 = 1. + self.rng.rng.exponential(1., n_agents)
        self.a = self.a0.copy(); self.b = self.b0.copy()
        self._consensus = deque(maxlen=1000); self._kl = deque(maxlen=1000); self._nobs = 0
    def process(self, state):
        phi = float(state.metadata.get('last_phi', 0.)); x = 1. if phi > self.threshold else 0.
        self.a += x; self.b += (1. - x); self._nobs += 1
        pm = self.a / (self.a + self.b + 1e-12); consensus = float(np.mean(pm))
        kl = float(np.mean(np.abs(pm - self.a0 / (self.a0 + self.b0 + 1e-12))))
        self._consensus.append(consensus); self._kl.append(kl)
        return StateDelta(psi_delta=1e-4*(consensus - 0.5)*state.psi,
                          logs=[f"Bayes:cons={consensus:.4f}"])
    def belief_state(self):
        pm = self.a / (self.a + self.b + 1e-12)
        return {'mean_belief': float(np.mean(pm)), 'belief_std': float(np.std(pm)),
                'consensus': self._consensus[-1] if self._consensus else 0.,
                'kl_from_prior': self._kl[-1] if self._kl else 0., 'n_obs': self._nobs}

class AnomalyDetector:
    """
    CUSUM + EWMA + Z-score anomaly detector.
    [BUG-2 FIX] gate_steps: after a collapse, baseline update is suspended
    for gate_steps steps so post-collapse phi≈0 does not contaminate the
    normal-operation baseline.  Samples are still scored (may be flagged)
    but do not shift mu/sigma.
    """
    def __init__(self, window=50, k_cusum=0.5, h_cusum=5., alpha_ewma=0.1, k_z=3., gate_steps=30):
        self.window = window; self.k = k_cusum; self.h = h_cusum
        self.alpha = alpha_ewma; self.k_z = k_z; self.gate_steps = gate_steps
        self._hist = deque(maxlen=window); self._cp = 0.; self._cn = 0.
        self._em = None; self._ev = 1.; self._bm = None; self._bs = 1.
        self._scores = deque(maxlen=10000); self._flags = deque(maxlen=10000)
        self._gate_counter = 0
    def notify_collapse(self):
        self._gate_counter = self.gate_steps
    def update(self, phi):
        gated = self._gate_counter > 0
        if gated: self._gate_counter -= 1
        if not gated:
            self._hist.append(phi)
        if len(self._hist) == self.window:
            self._bm = float(np.mean(self._hist)); self._bs = max(float(np.std(self._hist)), 1e-6)
        if self._bm is None:
            self._scores.append(0.); self._flags.append(0)
            return {'score': 0., 'anomaly': False, 'gated': gated}
        mu = self._bm; sg = self._bs
        self._cp = max(0, self._cp + (phi - mu)/sg - self.k)
        self._cn = max(0, self._cn - (phi - mu)/sg - self.k)
        cusum = max(self._cp, self._cn) / (self.h + 1e-12)
        if self._em is None: self._em = phi
        if not gated:
            self._em = self.alpha*phi + (1-self.alpha)*self._em
            self._ev = self.alpha*(phi - self._em)**2 + (1-self.alpha)*self._ev
        ewma = abs(phi - self._em) / (max(math.sqrt(self._ev), 1e-6) * self.k_z)
        arr = np.array(list(self._hist)) if self._hist else np.array([phi])
        mu_w = arr.mean(); sg_w = max(arr.std(), 1e-6)
        z = abs(phi - mu_w) / (sg_w * self.k_z + 1e-12)
        score = float(np.clip(max(cusum, ewma, z), 0., 1.))
        anom = score > 0.7 and not gated
        self._scores.append(score); self._flags.append(int(anom))
        return {'score': score, 'cusum': cusum, 'ewma': ewma, 'zscore': z,
                'anomaly': anom, 'gated': gated}
    @property
    def scores(self): return list(self._scores)
    @property
    def anomaly_flags(self): return list(self._flags)

class NoveltyEngineV91:
    VERSION = "9.1"; DATE = "2026-03-08"
    def __init__(self, validators=137, psi_dim=256, seed=42, n_workers=8,
                 qec_error_rate=0.05, spike_neurons=64, bayes_agents=50,
                 orch_base_rate=0.005, orch_ref_period=50, quiet=False):
        self.rng = RNG(seed); self.psi_dim = psi_dim
        psi0 = self.rng.randn_c(psi_dim); psi0 /= np.linalg.norm(psi0)
        g = np.eye(4, dtype=float); g[0, 0] = -1.
        self.state = EngineState(psi=psi0, time=0., validators=validators, g_mu_nu=g)
        self._g_history = deque(maxlen=3); self._g_history.append(g.copy())
        self._recovery_rng = self.rng.spawn()
        r = self.rng
        self.oracle       = ConsciousnessOracle()
        self.monoid       = MonoidModule()
        self.virtual_obs  = VirtualObserverModule()
        self.qec          = QuantumErrorCorrection(error_rate=qec_error_rate)
        self.spike_attn   = SpikingNeuralAttention(spike_neurons)
        self.twistor      = TwistorModule()
        self.holographic  = HolographicPlugin()
        self.spectral     = SpectralTripleModule()
        self.fractal      = FractalModule()
        self.satoshi      = SatoshiModule()
        self.scale        = ScaleCouplingModule()
        self.coalitions   = CoalitionsModule()
        self.soft_hair    = SoftHairModule()
        self.meas_horizon = MeasurementHorizonModule()
        self.orch_or      = OrchOR(r.spawn(), base_rate=orch_base_rate, ref_period=orch_ref_period)
        self.sublimation  = SublimationModule()
        self.mwi          = ManyWorldsModule(r.spawn())
        self.poe          = PoENetworkModule(validators, r.spawn())
        self.lindblad     = LindbladModule(min(8, psi_dim), r.spawn())
        self.blockchain   = BlockchainModule(r.spawn())
        self.chain_cx     = ChainComplexModule()
        self.homological  = HomologicalModule(self.chain_cx)
        self.bayes_agents = BayesianEpistemicAgents(bayes_agents, rng=r.spawn())
        self.info         = InfoStorageModule(validators)
        self.modules: List[ModuleInterface] = [
            self.oracle, self.monoid, self.scale, self.info,
            self.soft_hair, self.meas_horizon, self.satoshi, self.virtual_obs,
            self.mwi, self.poe, self.orch_or, self.sublimation,
            self.fractal, self.lindblad, self.coalitions, self.chain_cx,
            self.homological, self.blockchain, self.holographic,
            self.spectral, self.twistor,
            self.qec, self.spike_attn, self.bayes_agents,
        ]
        self.module_states: Dict[str, ModuleState] = {}
        for m in self.modules:
            if m.HAS_MODULE_STATE:
                self.module_states[m.__class__.__name__] = m.init_module_state(r.spawn())
        self.runner  = ParallelModuleRunner(max_workers=n_workers)
        self.anomaly = AnomalyDetector(window=50, gate_steps=30)
        self.metrics = {k: deque(maxlen=10000) for k in [
            'phi', 'ricci', 'purity', 'vn_entropy', 'b0', 'b1', 'b2', 'total_persistence',
            'collapse', 'mined', 'sublim_idx', 'qec_fidelity', 'spike_entropy',
            'bayes_consensus', 'bayes_kl', 'anomaly_score', 'step_time_ms',
            'orch_rate', 'ent_pairs', 'orch_refractory',
        ]}
        self.lock = threading.Lock()
        self._SIDX = {'material': 0, 'energy_beings': 1, 'pure_information': 2, 'cosmic_consciousness': 3}
        n_par = sum(1 for m in self.modules if m.STATELESS)
        n_ms  = sum(1 for m in self.modules if m.HAS_MODULE_STATE)
        if not quiet:
            print(f"NoveltyEngineV91 v{self.VERSION} ({self.DATE}) | "
                  f"dim={psi_dim} | {len(self.modules)} modules | {n_workers} workers")
            print(f"  Parallel: {n_par} | HAS_MODULE_STATE: {n_ms} | Serial: {len(self.modules)-n_par}")
            print(f"  [v9.0-A] Dynamic OrchOR: base={orch_base_rate} ref_period={orch_ref_period}")
            print(f"  [v9.1-B1] Post-collapse recovery injection: alpha=0.70")
            print(f"  [v9.1-B2] Anomaly detector collapse gating: {30} steps")
            print(f"  [v9.1-B3] QEC fidelity rolling window: 100 steps")

    def inject_psi(self, data: np.ndarray) -> None:
        v = data.flatten().astype(complex)
        n = min(len(v), self.psi_dim)
        new_psi = np.zeros(self.psi_dim, dtype=complex)
        new_psi[:n] = v[:n]
        nm = np.linalg.norm(new_psi)
        if nm < 1e-30: new_psi[0] = 1.0
        else: new_psi /= nm
        with self.lock:
            self.state = EngineState(
                psi=new_psi, time=self.state.time,
                validators=self.state.validators,
                g_mu_nu=self.state.g_mu_nu.copy(),
                metadata=self.state.metadata.copy()
            )

    def _phi(self): return compute_phi_iit(self.state.psi)
    def _update_metric(self, phi, dt=0.01):
        T = np.zeros((4, 4)); T[0, 0] = phi
        for i in range(1, 4): T[i, i] = phi / 3.
        self.state.g_mu_nu += 8 * math.pi * C.c * T * 1e-4 * dt
        self.state.g_mu_nu[0, 0] = min(self.state.g_mu_nu[0, 0], -0.1)
        self._g_history.append(self.state.g_mu_nu.copy())
        return compute_ricci_christoffel(list(self._g_history), dt)

    def step(self, dt=0.01) -> Dict:
        t0 = time.perf_counter()
        with self.lock:
            phi = self._phi()
            self.state.metadata.update({
                'last_phi': phi,
                'last_entangled': len(self.poe.pairs),
                'last_branches': len(self.mwi.branches),
            })
            deltas, self.module_states = self.runner.run(
                self.modules, self.state, self.module_states)
            new_state = aggregate_deltas(self.state, deltas, recovery_rng=self._recovery_rng)
            for pair in new_state.metadata.get('entangled_to_add', []): self.poe.pairs.add(pair)
            self.state = new_state
            if new_state.metadata.get('collapse_occurred', False):
                self.anomaly.notify_collapse()
            R = self._update_metric(self._phi(), dt); phi = self._phi()
            betti = self.chain_cx.emergence_indices
            b0, b1, b2 = betti.get('b0', 0), betti.get('b1', 0), betti.get('b2', 0)
            tp = betti.get('total_persistence', 0.)
            collapse = new_state.metadata.get('collapse_occurred', False)
            mined = bool(new_state.metadata.get('blocks_to_add', []))
            qec_ms = self.module_states.get('QuantumErrorCorrection', ModuleState(data={'fidelity_trace': deque()}))
            ft = qec_ms.data.get('fidelity_trace', deque())
            qec_fid = float(np.mean(list(ft))) if ft else 0.
            spk_ms = self.module_states.get('SpikingNeuralAttention', ModuleState(data={'_weights': np.ones(64)/64}))
            w = spk_ms.data.get('_weights', np.ones(64)/64)
            spike_ent = float(-np.sum(w[w > 0] * np.log(w[w > 0] + 1e-12)))
            bs = self.bayes_agents.belief_state()
            anom = self.anomaly.update(phi)
            ent_total = len(self.poe.pairs)
            orch_rate = self.orch_or.base_rate * (1. + math.log1p(ent_total / max(1, self.state.validators)))
            ref_remaining = self.orch_or._ref_counter
            step_ms = (time.perf_counter() - t0) * 1000
            for k, v in [('phi', phi), ('ricci', R), ('purity', self.lindblad.purity()),
                         ('vn_entropy', self.lindblad.von_neumann()),
                         ('b0', b0), ('b1', b1), ('b2', b2), ('total_persistence', tp),
                         ('collapse', int(collapse)), ('mined', int(mined)),
                         ('sublim_idx', self._SIDX.get(self.sublimation.current, 0)),
                         ('qec_fidelity', qec_fid), ('spike_entropy', spike_ent),
                         ('bayes_consensus', bs['consensus']), ('bayes_kl', bs['kl_from_prior']),
                         ('anomaly_score', anom['score']), ('step_time_ms', step_ms),
                         ('orch_rate', orch_rate), ('ent_pairs', ent_total),
                         ('orch_refractory', ref_remaining)]:
                self.metrics[k].append(v)
            return {'phi': phi, 'ricci_scalar': R, 'purity': self.lindblad.purity(),
                    'vn_entropy': self.lindblad.von_neumann(), 'b0': b0, 'b1': b1, 'b2': b2,
                    'total_persistence': tp, 'entangled_pairs': ent_total,
                    'mwi_branches': len(self.mwi.branches), 'collapse': collapse, 'mined': mined,
                    'chain_length': len(self.blockchain.chain), 'sublim_phase': self.sublimation.current,
                    'qec_fidelity': qec_fid, 'spike_entropy': spike_ent,
                    'bayes_consensus': bs['consensus'], 'bayes_kl': bs['kl_from_prior'],
                    'anomaly_score': anom['score'], 'anomaly': anom['anomaly'],
                    'anomaly_gated': anom.get('gated', False),
                    'orch_rate': orch_rate, 'orch_refractory': ref_remaining, 'step_ms': step_ms,
                    'qec_corrections': int(qec_ms.data.get('corrections', 0)),
                    'qec_errors': int(qec_ms.data.get('errors', 0)),
                    'bayes_belief_std': bs['belief_std'],
                    'bayes_mean_belief': bs['mean_belief'],
                    'logs': new_state.metadata.get('logs', [])}

    def run_steps(self, n=100, dt=0.01, verbose=True):
        results = []
        for i in range(n):
            m = self.step(dt); results.append(m)
            if verbose and (i % 100 == 0 or (m['collapse'] and verbose)):
                flag = 'C' if m['collapse'] else ('!' if m['anomaly'] else ' ')
                print(f"[{i:04d}]{flag} φ={m['phi']:.4f} R={m['ricci_scalar']:+.3e} "
                      f"β₁={m['b1']} QEC={m['qec_fidelity']:.3f} "
                      f"rate={m['orch_rate']:.5f} ref={m['orch_refractory']:2d} "
                      f"anom={m['anomaly_score']:.3f} {m['step_ms']:.1f}ms")
        return results

    def verify_determinism(self, n_steps=20, seed=None) -> bool:
        s = seed or 42
        def run():
            e = NoveltyEngineV91(validators=self.state.validators, psi_dim=self.psi_dim,
                                 seed=s, n_workers=1, quiet=True)
            return [e.step()['phi'] for _ in range(n_steps)]
        r1, r2 = run(), run()
        match = all(abs(a - b) < 1e-12 for a, b in zip(r1, r2))
        print(f"Determinism (n={n_steps}, serial): {'PASS' if match else 'FAIL'}")
        return match

    def benchmark(self, n=50):
        times = []
        for _ in range(n):
            t0 = time.perf_counter(); self.step(); times.append((time.perf_counter()-t0)*1000)
        return {'mean_ms': float(np.mean(times)), 'std_ms': float(np.std(times)),
                'min_ms': float(np.min(times)), 'max_ms': float(np.max(times)),
                'steps_per_s': 1000 / float(np.mean(times))}
