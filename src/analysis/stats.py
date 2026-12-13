"""İstatistik yardımcıları: güven aralığı ve eşleştirilmiş Wilcoxon testi (tam hesap, SciPy gerektirmez)."""
import itertools

import numpy as np

# t dağılımı, çift yönlü %95, serbestlik derecesi n-1 (n = tohum sayısı)
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
         19: 2.093, 20: 2.086, 29: 2.045, 30: 2.042}


def ci95(x) -> float:
    """Ortalamanın %95 güven aralığının yarı genişliği (± değeri)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return float("nan")
    t = _T975.get(n - 1, 1.96)
    return float(t * x.std(ddof=1) / np.sqrt(n))


def wilcoxon_exact(diff) -> float:
    """Eşleştirilmiş Wilcoxon işaretli sıra testi, çift yönlü p (tam dağılım, n <= 20 için).

    diff = yöntem − baz, aynı tohumlar üzerinden. Sıfır farklar atılır.
    """
    d = np.asarray(diff, dtype=float)
    d = d[(d != 0) & ~np.isnan(d)]
    n = len(d)
    if n == 0:
        return 1.0
    if n > 20:
        raise ValueError("tam hesap için tohum sayısı çok büyük")
    ranks = _rank(np.abs(d))
    total = ranks.sum()
    w_plus = ranks[d > 0].sum()
    obs = min(w_plus, total - w_plus)
    count = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = ranks[np.array(signs, dtype=bool)].sum()
        if min(w, total - w) <= obs + 1e-9:
            count += 1
    return count / 2 ** n


def _rank(a):
    """Ortalama sıra (eşitlerde sıraların ortalaması)."""
    order = np.argsort(a)
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def mannwhitney_exact(a, b) -> float:
    """İki bağımsız küçük örnek için tam (permütasyon) Mann–Whitney testi, iki yönlü.
    Bütün C(n1+n2, n1) ayrım sayılır; istatistik = a grubunun sıra toplamı."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    ranks = _rank(pooled)
    n1, n = len(a), len(pooled)
    mid = n1 * (n + 1) / 2
    obs = abs(ranks[:n1].sum() - mid)
    count = total = 0
    for idx in itertools.combinations(range(n), n1):
        total += 1
        if abs(ranks[list(idx)].sum() - mid) >= obs - 1e-9:
            count += 1
    return count / total


def holm(pvals) -> list:
    """Holm–Bonferroni düzeltmesi: düzeltilmiş p değerleri (aynı sırada). NaN'lar dokunulmadan kalır."""
    p = np.asarray(pvals, dtype=float)
    idx = [i for i in np.argsort(p) if not np.isnan(p[i])]
    m = len(idx)
    out = p.copy()
    running = 0.0
    for k, i in enumerate(idx):
        running = max(running, min(1.0, (m - k) * p[i]))
        out[i] = running
    return out.tolist()
