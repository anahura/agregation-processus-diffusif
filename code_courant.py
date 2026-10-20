import numpy as np
import random
import matplotlib.pyplot as plt


# simulation dla avec courant (pas a pas quand courant > 0)
def simu(taille, n_part, courant=0.2, angle_deg=270):
    angle = np.radians(angle_deg)
    ux = np.cos(angle)
    uy = np.sin(angle)

    # probabilites des 4 directions (droite, gauche, haut, bas)
    p0 = (1 + courant * ux) / 4
    p1 = (1 - courant * ux) / 4
    p2 = (1 + courant * uy) / 4
    p3 = (1 - courant * uy) / 4
    print("probas (droite, gauche, haut, bas) :", p0, p1, p2, p3)
    if courant > 0:
        print("lc =", 1 / (2 * courant))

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
        if courant == 0:
            r_kill = 20.0 * r_spawn
        else:
            r_kill = min(3.0 * r_spawn, c - 2)

        if r_spawn + 3 >= c:
            print("arret proche du bord :", len(rayons), "collees")
            break

        n_lancees = n_lancees + 1

        # depart sur le cercle
        theta = random.uniform(0, 2 * np.pi)
        x = int(c + r_spawn * np.cos(theta))
        y = int(c + r_spawn * np.sin(theta))

        while True:
            d = np.sqrt((x - c) ** 2 + (y - c) ** 2)
            if d > r_kill:
                break

            # grand saut seulement s'il n'y a pas de courant
            if courant == 0:
                longueur = d - rmax - 2
                if longueur >= 2:
                    theta = random.uniform(0, 2 * np.pi)
                    x = int(x + longueur * np.cos(theta))
                    y = int(y + longueur * np.sin(theta))
                    continue

            if x < 1 or x >= taille - 1 or y < 1 or y >= taille - 1:
                break

            # contact avec un voisin
            if grille[x + 1, y] == 1 or grille[x - 1, y] == 1 or grille[x, y + 1] == 1 or grille[x, y - 1] == 1:
                grille[x, y] = 1
                pos.append((x, y))
                r = np.sqrt((x - c) ** 2 + (y - c) ** 2)
                rayons.append(r)
                if r > rmax:
                    rmax = r
                break

            # pas biaise selon le courant
            tirage = random.random()
            if tirage < p0:
                x = x + 1
            elif tirage < p0 + p1:
                x = x - 1
            elif tirage < p0 + p1 + p2:
                y = y + 1
            else:
                y = y - 1

    print(len(rayons), "collees sur", n_lancees, "lancees")
    return grille, np.array(rayons), np.array(pos)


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


# affichage
def tracer(grille, pos, courant, angle_deg):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    ordre = np.ones(grille.shape) * np.nan
    for i in range(len(pos)):
        ordre[pos[i][0], pos[i][1]] = i
    axes[0].imshow(ordre.T, origin='lower', cmap='viridis')
    if courant > 0:
        t = grille.shape[0]
        a = np.radians(angle_deg)
        axes[0].arrow(0.15 * t, 0.85 * t, 0.15 * t * np.cos(a), 0.15 * t * np.sin(a),
                      width=0.01 * t, color='red')
        axes[0].text(0.15 * t, 0.80 * t, 'courant', color='red')
    axes[0].set_title("DLA avec courant")

    x = pos[:, 0].astype(float)
    y = pos[:, 1].astype(float)
    somme_x = 0.0
    somme_y = 0.0
    somme_x2 = 0.0
    somme_y2 = 0.0
    n_liste = []
    rg_liste = []
    for i in range(len(x)):
        somme_x = somme_x + x[i]
        somme_y = somme_y + y[i]
        somme_x2 = somme_x2 + x[i] ** 2
        somme_y2 = somme_y2 + y[i] ** 2
        k = i + 1
        if k >= 2:
            rg_k = np.sqrt(somme_x2 / k - (somme_x / k) ** 2 + somme_y2 / k - (somme_y / k) ** 2)
            n_liste.append(k)
            rg_liste.append(rg_k)
    n = np.array(n_liste)
    rg = np.array(rg_liste)
    axes[1].loglog(n, rg, label='simu')
    axes[1].loglog(n, rg[-1] * (n / n[-1]) ** (1 / 1.71), 'k--', label='pente 1/1.71')
    axes[1].loglog(n, rg[-1] * (n / n[-1]) ** (1 / 2), 'r:', label='pente 1/2')
    if courant > 0:
        axes[1].axhline(1 / (2 * courant), color='gray', ls='--', label='lc')
    axes[1].set_xlabel('n')
    axes[1].set_ylabel('Rg')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("figures/courant_comparaison.png")
    plt.show()


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    courant = 0.2
    angle_deg = 270
    grille, rayons, pos = simu(401, 4000, courant=courant, angle_deg=angle_deg)
    print("D rayon giration :", dim_rg(pos))
    print("D box-counting :", dim_box(grille))
    tracer(grille, pos, courant, angle_deg)

