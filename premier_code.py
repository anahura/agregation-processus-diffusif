import numpy as np
import random
import matplotlib.pyplot as plt


# simulation dla en 2d (avec proba de collage s)
def simu(taille, n_part, s=1.0):
    grille = np.zeros((taille, taille))
    c = taille // 2
    grille[c, c] = 1

    pos = []
    pos.append((c, c))
    rayons = []
    rmax = 1.0
    n_lancees = 0

    while len(rayons) < n_part:
        r_spawn = rmax + 5.0
        r_kill = 20.0 * r_spawn

        if r_spawn + 3 >= c:
            print("arret proche du bord :", len(rayons), "particules collees")
            break

        n_lancees = n_lancees + 1

        # position de depart sur le cercle
        theta = random.uniform(0, 2 * np.pi)
        x = int(c + r_spawn * np.cos(theta))
        y = int(c + r_spawn * np.sin(theta))

        while True:
            d = np.sqrt((x - c) ** 2 + (y - c) ** 2)
            if d > r_kill:
                break

            # grand saut quand on est loin de l'agregat
            longueur = d - rmax - 2
            if longueur >= 2:
                theta = random.uniform(0, 2 * np.pi)
                x = int(x + longueur * np.cos(theta))
                y = int(y + longueur * np.sin(theta))
                continue

            if x < 1 or x >= taille - 1 or y < 1 or y >= taille - 1:
                break

            # si un des 4 voisins est occupe, la particule colle avec proba s
            if grille[x + 1, y] == 1 or grille[x - 1, y] == 1 or grille[x, y + 1] == 1 or grille[x, y - 1] == 1:
                if random.random() < s:
                    grille[x, y] = 1
                    pos.append((x, y))
                    r = np.sqrt((x - c) ** 2 + (y - c) ** 2)
                    rayons.append(r)
                    if r > rmax:
                        rmax = r
                    break

            # marche aleatoire sur les 4 directions
            choix = random.randint(0, 3)
            xn = x
            yn = y
            if choix == 0:
                xn = x + 1
            elif choix == 1:
                xn = x - 1
            elif choix == 2:
                yn = y + 1
            else:
                yn = y - 1

            # si s < 1 on peut rebondir sur l'agregat
            if grille[xn, yn] == 1:
                continue
            x = xn
            y = yn

    print(len(rayons), "collees sur", n_lancees, "lancees")
    return grille, np.array(rayons), np.array(pos)


# dimension fractale masse-rayon
def dim_masse(rayons):
    rmax = np.max(rayons)
    rs = np.logspace(np.log10(3.0), np.log10(0.5 * rmax), 20)
    N = []
    for r in rs:
        N.append(np.sum(rayons <= r) + 1)
    coeffs = np.polyfit(np.log(rs), np.log(N), 1)
    return coeffs[0], coeffs[1]


# dimension par rayon de giration
def dim_rg(pos):
    x = pos[:, 0].astype(float)
    y = pos[:, 1].astype(float)
    somme_x = 0.0
    somme_y = 0.0
    somme_x2 = 0.0
    somme_y2 = 0.0
    ns = []
    rgs = []
    for i in range(len(x)):
        somme_x = somme_x + x[i]
        somme_y = somme_y + y[i]
        somme_x2 = somme_x2 + x[i] ** 2
        somme_y2 = somme_y2 + y[i] ** 2
        n = i + 1
        if n >= 50:
            mx = somme_x / n
            my = somme_y / n
            rg = np.sqrt(somme_x2 / n - mx ** 2 + somme_y2 / n - my ** 2)
            ns.append(n)
            rgs.append(rg)
    coeffs = np.polyfit(np.log(rgs), np.log(ns), 1)
    return coeffs[0]


# dimension box counting
def dim_box(grille):
    xs, ys = np.nonzero(grille)
    x0 = xs.min()
    y0 = ys.min()
    cote = max(xs.max() - x0, ys.max() - y0) + 1
    tailles = []
    n_boites = []
    s = 2
    while s <= cote / 4:
        boites = set()
        for i in range(len(xs)):
            bx = (xs[i] - x0) // s
            by = (ys[i] - y0) // s
            boites.add((bx, by))
        tailles.append(s)
        n_boites.append(len(boites))
        s = s * 2
    coeffs = np.polyfit(np.log(tailles), np.log(n_boites), 1)
    return -coeffs[0]


# fonction de correlation c(r) en comptant les paires de particules
def corr_densite(pos, r_max, n_echantillon=300):
    x = pos[:, 0].astype(float)
    y = pos[:, 1].astype(float)
    n = len(pos)
    m = min(n_echantillon, n)
    indices = np.random.choice(n, m, replace=False)

    comptes = np.zeros(r_max)
    for i in indices:
        dx = x - x[i]
        dy = y - y[i]
        d = np.sqrt(dx * dx + dy * dy)
        for r in range(1, r_max + 1):
            comptes[r - 1] = comptes[r - 1] + np.sum((d >= r - 0.5) & (d < r + 0.5))

    rayons = np.arange(1, r_max + 1)
    aire = 2 * np.pi * rayons
    c = comptes / (m * aire)
    return rayons, c


# moyenne de c(r) sur plusieurs agregats (table I de l'article)
def table_1():
    print("table I : fonction de correlation")
    n_agregats = 6
    corrs = []
    dims_rg = []
    rgs = []

    for i in range(n_agregats):
        random.seed(100 + i)
        np.random.seed(100 + i)
        _, _, pos = simu(401, 3000)
        rs, c = corr_densite(pos, 60)
        corrs.append(c)
        dims_rg.append(dim_rg(pos))
        x = pos[:, 0].astype(float)
        y = pos[:, 1].astype(float)
        rgs.append(np.sqrt(x.var() + y.var()))
        print("agregat", i + 1, "fini")

    corrs = np.array(corrs)
    c_moy = corrs.mean(axis=0)
    c_std = corrs.std(axis=0)

    As = []
    for c in corrs:
        m = (rs >= 3) & (rs <= 27) & (c > 0)
        pente = np.polyfit(np.log(rs[m]), np.log(c[m]), 1)[0]
        As.append(-pente)
    A = np.mean(As)
    err_A = np.std(As) / np.sqrt(n_agregats)

    m = (rs >= 3) & (rs <= 27) & (c_moy > 0)
    coeffs = np.polyfit(np.log(rs[m]), np.log(c_moy[m]), 1)
    exp = coeffs[0]
    pref = np.exp(coeffs[1])

    print("A =", A, "+-", err_A, "=> D = 2 - A =", 2 - A)
    print("D (Rg) =", np.mean(dims_rg), "+-", np.std(dims_rg) / np.sqrt(n_agregats))
    print("article : A = 0.343, D = 1.66, D(Rg) = 1.70")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.errorbar(rs, c_moy, yerr=c_std, fmt='o', ms=3, label='moyenne')
    rf = np.linspace(3, 27, 50)
    ax.plot(rf, pref * rf ** exp, 'r-', label='fit')
    ax.axvline(np.mean(rgs), color='gray', ls='--', label='Rg moyen')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('r')
    ax.set_ylabel('c(r)')
    ax.set_title('correlation densite-densite')
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/correlation_table1.png")
    plt.close()


# test de quelques probabilites de collage s
def universalite():
    print("universalite : proba de collage s < 1")
    valeurs_s = [1.0, 0.5, 0.1]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    for i in range(len(valeurs_s)):
        s = valeurs_s[i]
        random.seed(7)
        np.random.seed(7)
        g, _, pos = simu(401, 3000, s=s)
        rs, c = corr_densite(pos, 60)
        m = (rs >= 10) & (rs <= 35) & (c > 0)
        pente = np.polyfit(np.log(rs[m]), np.log(c[m]), 1)[0]
        print("s =", s, "pente c(r) =", pente, "D_rg =", dim_rg(pos))

        xs, ys = np.nonzero(g)
        axes[i].imshow(g[xs.min():xs.max()+1, ys.min():ys.max()+1].T, origin='lower', cmap='binary')
        axes[i].set_title("s = " + str(s))
        axes[i].set_xticks([])
        axes[i].set_yticks([])

        axes[3].loglog(rs, c, 'o-', ms=3, label="s = " + str(s))

    r = np.linspace(5, 50, 10)
    axes[3].loglog(r, 0.6 * r ** -0.34, 'k--', label='pente -0.34')
    axes[3].set_xlabel('r')
    axes[3].set_ylabel('c(r)')
    axes[3].set_title('c(r) selon s')
    axes[3].legend()
    plt.tight_layout()
    plt.savefig("figures/universalite_collage.png")
    plt.close()


# affichage de la dla de base
def tracer(grille, rayons, pos, D, b):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ordre = np.ones(grille.shape) * np.nan
    for i in range(len(pos)):
        ordre[pos[i][0], pos[i][1]] = i
    axes[0].imshow(ordre.T, origin='lower', cmap='viridis')
    axes[0].set_title("DLA")

    comptes, bords, _ = axes[1].hist(rayons, bins=40, alpha=0.6, label='simu')
    dr = bords[1] - bords[0]
    r = np.linspace(1, rayons.max(), 200)
    axes[1].plot(r, D * np.exp(b) * r ** (D - 1) * dr, 'r-', label='loi theorique')
    axes[1].set_title('distribution des rayons')
    axes[1].set_xlabel('r')
    axes[1].set_ylabel('nombre')
    axes[1].legend()

    rs = np.logspace(0, np.log10(rayons.max()), 40)
    N = []
    for rr in rs:
        N.append(np.sum(rayons <= rr) + 1)
    axes[2].loglog(rs, N, 'o', label='N(r)')
    axes[2].loglog(rs, np.exp(b) * rs ** D, 'r-', label='fit')
    axes[2].axvline(rayons.max() / 2, color='gray', ls='--', label='rmax/2')
    axes[2].set_xlabel('r')
    axes[2].set_ylabel('N(r)')
    axes[2].set_title('masse-rayon')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("figures/dla_base.png")
    plt.show()


if __name__ == "__main__":
    grille, rayons, pos = simu(401, 5000)
    D, b = dim_masse(rayons)
    print("D masse-rayon :", D)
    print("D rayon giration :", dim_rg(pos))
    print("D box-counting :", dim_box(grille))
    print("attendu en 2D : environ 1.71")
    tracer(grille, rayons, pos, D, b)

    table_1()
    universalite()

