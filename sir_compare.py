"""
Step-size comparison and convergence study for the SIR model.

Explicit Euler and Heun are run with the step sizes of the step-size experiment
(h = 2, 1, 0.5, 0.25, 0.125 days) on:
  (a) the reference problem (beta = 0.3, gamma = 0.1), compared with a
      tight-tolerance reference solution (DOP853, rtol = atol = 1e-12);
  (b) two special cases with exact solutions, which need no reference:
      - gamma = 0: logistic solution, eq. (6) of the report;
      - beta = 0:  exponential solution, eq. (7) of the report.

Outputs: printed tables and the log-log figure accuracy_loglog.pdf.
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 1000.0
Y0 = np.array([990.0, 10.0, 0.0])   # (S, I, R)
T0, T1 = 0.0, 160.0
STEPS = [2.0, 1.0, 0.5, 0.25, 0.125]
I_PEAK_ANALYTIC = 303.813            # eq. (2)


def rhs(y, beta, gamma):
    """Right-hand side f(y) of the SIR system (1)."""
    S, I, R = y
    infection = beta * S * I / N
    return np.array([-infection, infection - gamma * I, gamma * I])


def euler_step(y, h, beta, gamma):
    """Explicit Euler: y_{n+1} = y_n + h f(y_n)."""
    return y + h * rhs(y, beta, gamma)


def heun_step(y, h, beta, gamma):
    """Heun (improved Euler): average of the slopes at both ends of the step."""
    k1 = rhs(y, beta, gamma)
    y_pred = y + h * k1
    return y + 0.5 * h * (k1 + rhs(y_pred, beta, gamma))


METHODS = [("Euler", euler_step), ("Heun", heun_step)]


def solve_on_grid(step, h, beta, gamma, y0=Y0, t_end=T1):
    """Fixed-step integration on t_n = n h (multiplication, not repeated addition)."""
    n_steps = round((t_end - T0) / h)
    t = T0 + h * np.arange(n_steps + 1)
    Y = np.empty((n_steps + 1, 3))
    Y[0] = y0
    for n in range(n_steps):
        Y[n + 1] = step(Y[n], h, beta, gamma)
    return t, Y


def observed_orders(errors):
    """p_k = log2(e(h_k) / e(h_{k+1})) for successive halvings."""
    e = np.asarray(errors)
    return np.log2(e[:-1] / e[1:])


# ----------------------------------------------------------------------
# (a) Reference problem against a numerical reference
# ----------------------------------------------------------------------
def reference_problem():
    beta, gamma = 0.3, 0.1
    ref = solve_ivp(lambda t, y: rhs(y, beta, gamma), (T0, T1), Y0,
                    method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)
    t_fine = np.linspace(T0, T1, 1_600_001)
    I_fine = ref.sol(t_fine)[1]
    k = np.argmax(I_fine)
    print("Reference problem, reference = DOP853 (rtol = atol = 1e-12)")
    print(f"  peak I = {I_fine[k]:.4f} at day {t_fine[k]:.3f}  "
          f"(analytic, eq. 2: {I_PEAK_ANALYTIC})")
    print(f"  S(160) = {ref.sol(T1)[0]:.4f}")
    print()

    header = (f"{'method':<8}{'h':>7}{'peak day':>10}{'peak I':>11}{'|peak err|':>12}"
              f"{'S(160)':>10}{'err_end':>11}{'err_max':>11}{'order_end':>11}"
              f"{'min y':>9}{'|sum-N|':>10}")
    print(header)
    print("-" * len(header))

    results = {}
    for name, step in METHODS:
        err_end_list = []
        for h in STEPS:
            t, Y = solve_on_grid(step, h, beta, gamma)
            exact = ref.sol(t).T
            err_end = np.max(np.abs(Y[-1] - exact[-1]))
            err_max = np.max(np.abs(Y - exact))
            kp = np.argmax(Y[:, 1])
            peak_I, peak_day = Y[kp, 1], t[kp]
            err_end_list.append(err_end)
            results[(name, h)] = (err_end, err_max)
            orders = observed_orders(err_end_list)
            order = f"{orders[-1]:11.2f}" if len(orders) else " " * 11
            print(f"{name:<8}{h:>7.3f}{peak_day:>10.2f}{peak_I:>11.3f}"
                  f"{abs(peak_I - I_PEAK_ANALYTIC):>12.3f}{Y[-1, 0]:>10.3f}"
                  f"{err_end:>11.4f}{err_max:>11.4f}{order}"
                  f"{Y.min():>9.3f}{np.max(np.abs(Y.sum(axis=1) - N)):>10.1e}")
        print()
    return results


# ----------------------------------------------------------------------
# (b) Special cases with exact solutions
# ----------------------------------------------------------------------
def exact_logistic(t, beta=0.3):
    """gamma = 0: I(t) = M I0 / (I0 + S0 exp(-beta M t / N)), S = M - I, R = 0."""
    S0, I0 = Y0[0], Y0[1]
    M = S0 + I0
    I = M * I0 / (I0 + S0 * np.exp(-beta * M * t / N))
    return np.stack([M - I, I, np.zeros_like(t)], axis=1)


def exact_exponential(t, gamma=0.1):
    """beta = 0: S = S0, I = I0 exp(-gamma t), R = R(0) + I0 (1 - exp(-gamma t))."""
    S0, I0, R0 = Y0
    I = I0 * np.exp(-gamma * t)
    return np.stack([np.full_like(t, S0), I, R0 + I0 * (1 - np.exp(-gamma * t))], axis=1)


def exact_cases():
    print("Special cases with exact solutions (global error at t = 160)")
    cases = [
        ("logistic, gamma = 0", dict(beta=0.3, gamma=0.0), exact_logistic),
        ("exponential, beta = 0", dict(beta=0.0, gamma=0.1), exact_exponential),
    ]
    rows = {}
    for label, pars, exact_fun in cases:
        print(f"  {label}")
        print(f"  {'method':<8}{'h':>7}{'err_end':>12}{'order':>10}")
        for name, step in METHODS:
            errs = []
            for h in STEPS:
                t, Y = solve_on_grid(step, h, pars["beta"], pars["gamma"])
                err = np.max(np.abs(Y - exact_fun(t)))
                errs.append(err)
                rows[(label, name, h)] = err
            orders = observed_orders(errs)
            for i, h in enumerate(STEPS):
                order = f"{orders[i - 1]:10.2f}" if i > 0 else " " * 10
                print(f"  {name:<8}{h:>7.3f}{errs[i]:>12.3e}{order}")
        print()
    return rows


# ----------------------------------------------------------------------
# Figure: error at t = 160 against h, reference slopes 1 and 2
# ----------------------------------------------------------------------
def make_figure(results):
    h = np.array(STEPS)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for name, marker in [("Euler", "o"), ("Heun", "s")]:
        err = np.array([results[(name, hh)][0] for hh in STEPS])
        ax.loglog(h, err, marker=marker, label=name)
    c1 = 0.8 * results[("Euler", 2.0)][0] / 2.0
    c2 = 0.8 * results[("Heun", 2.0)][0] / 4.0
    ax.loglog(h, c1 * (h / 2.0), "k--", lw=0.9, label=r"slope 1")
    ax.loglog(h, c2 * (h / 2.0) ** 2, "k:", lw=0.9, label=r"slope 2")
    ax.set_xlabel("step size $h$ (days)")
    ax.set_ylabel("error at $t = 160$ (individuals)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("accuracy_loglog.pdf")
    print("Figure written: accuracy_loglog.pdf")


if __name__ == "__main__":
    res = reference_problem()
    exact_cases()
    make_figure(res)
