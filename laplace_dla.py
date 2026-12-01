import numpy as np
import random
import matplotlib.pyplot as plt


# simulation dla simple (copie de premier_code.py)
def simu(taille, n_part):
    grille = np.zeros((taille, taille))
    c = taille // 2
    grille[c, c] = 1
    pos = []
    pos.append((c, c))
    rayons = []
    rmax = 1.0

    while len(rayons) < n_part:
        r_spawn = rmax + 5.0
        r_kill = 20.0 * r_spawn
        if r_spawn + 3 >= c - 5:
            break
        theta = random.uniform(0, 2 * np.pi)
        x = int(c + r_spawn * np.cos(theta))
        y = int(c + r_spawn * np.sin(theta))
        while True:
            d = np.sqrt((x - c) ** 2 + (y - c) ** 2)
            if d > r_kill:
                break
            longueur = d - rmax - 2
            if longueur >= 2:
                theta = random.uniform(0, 2 * np.pi)
                x = int(x + longueur * np.cos(theta))
                y = int(y + longueur * np.sin(theta))
                continue
            if x < 1 or y < 1 or x > taille - 2 or y > taille - 2:
                break
            if grille[x + 1, y] == 1 or grille[x - 1, y] == 1 or grille[x, y + 1] == 1 or grille[x, y - 1] == 1:
                grille[x, y] = 1
                pos.append((x, y))
                r = np.sqrt((x - c) ** 2 + (y - c) ** 2)
                rayons.append(r)
                if r > rmax:
                    rmax = r
                break
            choix = random.randint(0, 3)
            if choix == 0:
                x = x + 1
            elif choix == 1:
                x = x - 1
            elif choix == 2:
                y = y + 1
            else:
                y = y - 1

    return grille, np.array(rayons), np.array(pos)


# probas d'arrivee avec des sondes
def sondes(grille, n_sondes):
    taille = grille.shape[0]
    c = taille // 2
    xs, ys = np.nonzero(grille)
    rmax = np.sqrt((xs - c) ** 2 + (ys - c) ** 2).max()
    r_spawn = rmax + 5
    r_kill = 20 * r_spawn
    arr = np.zeros(grille.shape)
    ok = 0
    while ok < n_sondes:
        theta = random.uniform(0, 2 * np.pi)
        x = int(c + r_spawn * np.cos(theta))
        y = int(c + r_spawn * np.sin(theta))
        while True:
            d = np.sqrt((x - c) ** 2 + (y - c) ** 2)
            if d > r_kill:
                break
            longueur = d - rmax - 2
            if longueur >= 2:
                theta = random.uniform(0, 2 * np.pi)
                x = int(x + longueur * np.cos(theta))
                y = int(y + longueur * np.sin(theta))
                continue
            if x < 1 or y < 1 or x > taille - 2 or y > taille - 2:
                break
            if grille[x + 1, y] == 1 or grille[x - 1, y] == 1 or grille[x, y + 1] == 1 or grille[x, y - 1] == 1:
                arr[x, y] = arr[x, y] + 1
                ok = ok + 1
                break
            choix = random.randint(0, 3)
            if choix == 0:
                x = x + 1
            elif choix == 1:
                x = x - 1
            elif choix == 2:
                y = y + 1
            else:
                y = y - 1
    return arr / n_sondes


# ecrantage : 1re vs 2e moitie et sondes sur agregat fige
def ecrantage():
    print("partie 1 : ecrantage")
    random.seed(21)
    np.random.seed(21)
    taille = 301
    g, rayons, pos = simu(taille, 2000)
    c = taille // 2

    m = len(pos) // 2
    p1 = pos[:m]
    p2 = pos[m:]
    r1 = np.sqrt((p1[:, 0] - c) ** 2 + (p1[:, 1] - c) ** 2)
    r2 = np.sqrt((p2[:, 0] - c) ** 2 + (p2[:, 1] - c) ** 2)
    print("fraction 2e moitie dans r < rmax1/2 :", np.mean(r2 < 0.5 * r1.max()))

    random.seed(0)
    rmax = rayons.max()
    p = sondes(g, 20000)
    perim = p > 0
    xs, ys = np.nonzero(perim)
    r_sites = np.sqrt((xs - c) ** 2 + (ys - c) ** 2)
    p_sites = p[perim]
    print("proba dans r < rmax/2 :", p_sites[r_sites < rmax / 2].sum())
    print("proba dans r > 3*rmax/4 :", p_sites[r_sites > 0.75 * rmax].sum())

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    axes[0].plot(p1[:, 0], p1[:, 1], 's', ms=1.5, color='tab:blue', label='1re moitie')
    axes[0].plot(p2[:, 0], p2[:, 1], 's', ms=1.5, color='tab:orange', label='2e moitie')
    axes[0].set_aspect('equal')
    axes[0].legend(markerscale=4)
    axes[0].set_title('ecrantage')

    carte = np.ones(g.shape) * np.nan
    carte[perim] = np.log10(p_sites)
    xa, ya = np.nonzero(g)
    x0 = max(xa.min() - 2, 0)
    x1 = min(xa.max() + 3, taille)
    y0 = max(ya.min() - 2, 0)
    y1 = min(ya.max() + 3, taille)
    axes[1].imshow(g[x0:x1, y0:y1].T, origin='lower', cmap='Greys', vmax=3)
    im = axes[1].imshow(carte[x0:x1, y0:y1].T, origin='lower', cmap='inferno')
    plt.colorbar(im, ax=axes[1], label='log10(proba)')
    axes[1].set_title('ou arrivent les particules')
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    ordre = np.argsort(r_sites)
    r_trie = r_sites[ordre]
    p_trie = p_sites[ordre]
    cumul = []
    somme = 0.0
    for val in p_trie:
        somme = somme + val
        cumul.append(somme)
    axes[2].plot(r_trie / rmax, cumul, label='proba cumulee')
    rt = np.sort(rayons)
    axes[2].plot(rt / rmax, np.arange(1, len(rt) + 1) / len(rt), label='masse cumulee')
    axes[2].set_xlabel('r / rmax')
    axes[2].set_ylabel('fraction')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("figures/ecrantage.png")
    plt.close()


# resolution de laplace par methode de jacobi
def resoudre_jacobi(u, fixe, tol=1e-6, n_max=5000):
    u_new = u.copy()
    for it in range(n_max):
        u_new[1:-1, 1:-1] = 0.25 * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2])
        u_new[fixe] = u[fixe]
        diff = np.max(np.abs(u_new - u))
        u[:, :] = u_new
        if diff < tol:
            return u, it + 1
    print("pas converge en", n_max, "iterations, diff =", diff)
    return u, n_max


# comparaison laplace contre marcheurs
def comparer():
    print("partie 2 : laplace vs marcheurs")
    random.seed(31)
    np.random.seed(31)
    taille = 201
    n_sondes = 50000
    grille, rayons, _ = simu(taille, 1000)
    rmax = rayons.max()
    R_ext = taille // 2 - 2
    print("rmax =", rmax, "R_ext =", R_ext)

    # recherche du perimetre (cases vides voisines de l'agregat)
    perim = np.zeros(grille.shape, dtype=bool)
    for x in range(1, taille - 1):
        for y in range(1, taille - 1):
            if grille[x, y] == 0:
                if grille[x + 1, y] == 1 or grille[x - 1, y] == 1 or grille[x, y + 1] == 1 or grille[x, y - 1] == 1:
                    perim[x, y] = True

    abs_sites = (grille == 1) | perim
    c = taille // 2
    x, y = np.indices(grille.shape)
    exterieur = (x - c) ** 2 + (y - c) ** 2 > R_ext ** 2
    fixe = abs_sites | exterieur

    u = np.ones(grille.shape)
    u[abs_sites] = 0.0
    u, n_it = resoudre_jacobi(u, fixe)
    print("jacobi fini en", n_it, "iterations")

    # flux sur le perimetre
    v = np.zeros(grille.shape)
    v[1:-1, 1:-1] = 0.25 * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2])
    v[~perim] = 0.0
    p_lap = v / v.sum()

    random.seed(1)
    p_mar = sondes(grille, n_sondes)

    a = p_lap[perim]
    b = p_mar[perim]
    assez = b * n_sondes >= 20
    ecart = (b[assez] - a[assez]) / a[assez]
    print("sites >= 20 coups :", assez.sum())
    print("ecart moy :", ecart.mean(), "std :", ecart.std())
    print("bruit attendu :", np.mean(1 / np.sqrt(b[assez] * n_sondes)))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    axes[0].loglog(a, np.maximum(b, 0.3 / n_sondes), '.', ms=3, alpha=0.5)
    l = np.logspace(np.log10(max(a.min(), 1e-8)), np.log10(a.max()), 10)
    axes[0].loglog(l, l, 'r-', label='y = x')
    axes[0].axhline(1 / n_sondes, color='gray', ls='--', label='1/n_sondes')
    axes[0].set_xlabel('laplace (jacobi)')
    axes[0].set_ylabel('marcheurs')
    axes[0].legend()

    im = axes[1].imshow(np.where(grille == 1, np.nan, u).T, origin='lower', cmap='viridis')
    plt.colorbar(im, ax=axes[1], label='u')
    axes[1].contour(u.T, levels=[0.1, 0.2, 0.3, 0.4], colors='white', linewidths=0.6)
    axes[1].set_xlim(c - 1.3 * rmax, c + 1.3 * rmax)
    axes[1].set_ylim(c - 1.3 * rmax, c + 1.3 * rmax)
    axes[1].set_title('potentiel u')

    fiables = a > 1e-6
    axes[2].hist(np.log10(a[fiables]), bins=40)
    axes[2].set_xlabel('log10(proba)')
    axes[2].set_ylabel('nb de sites')

    plt.tight_layout()
    plt.savefig("figures/laplace_contre_marcheurs.png")
    plt.close()


if __name__ == "__main__":
    ecrantage()
    comparer()

