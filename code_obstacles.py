import numpy as np
import random
import matplotlib.pyplot as plt


# simulation dla avec obstacles et courant (marche pas a pas)
def simu(taille, n_part, obs=None, courant=0.0, angle_deg=0.0, s=1.0, r_stop=None):
    grille = np.zeros((taille, taille))
    c = taille // 2
    grille[c, c] = 1

    angle = np.radians(angle_deg)
    ux = np.cos(angle)
    uy = np.sin(angle)
    p0 = (1 + courant * ux) / 4
    p1 = (1 - courant * ux) / 4
    p2 = (1 + courant * uy) / 4

    if obs is not None and obs.any():
        xs, ys = np.nonzero(obs)
        r_obs = float(np.sqrt((xs - c) ** 2 + (ys - c) ** 2).max())
    else:
        r_obs = 0.0

    pos = []
    pos.append((c, c))
    rayons = []
    rmax = 1.0
    n_lancees = 0

    while len(rayons) < n_part:
        r_spawn = max(rmax + 5.0, r_obs + 3.0)
        r_kill = min(3.0 * r_spawn, c - 2)

        if r_spawn + 3 >= c - 5:
            print("arret proche du bord :", len(rayons), "collees")
            break
        if r_stop is not None and rmax >= r_stop:
            print("arret limite zone obstacles :", len(rayons), "collees")
            break

        n_lancees = n_lancees + 1
        theta = random.uniform(0, 2 * np.pi)
        x = int(c + r_spawn * np.cos(theta))
        y = int(c + r_spawn * np.sin(theta))

        while True:
            d = np.sqrt((x - c) ** 2 + (y - c) ** 2)
            if d > r_kill:
                break

            if x < 1 or y < 1 or x > taille - 2 or y > taille - 2:
                break

            # si un voisin est occupe, la particule colle avec proba s
            if grille[x + 1, y] == 1 or grille[x - 1, y] == 1 or grille[x, y + 1] == 1 or grille[x, y - 1] == 1:
                if random.random() < s:
                    grille[x, y] = 1
                    pos.append((x, y))
                    r = np.sqrt((x - c) ** 2 + (y - c) ** 2)
                    rayons.append(r)
                    if r > rmax:
                        rmax = r
                    break

            # pas biaise
            tirage = random.random()
            xn = x
            yn = y
            if tirage < p0:
                xn = x + 1
            elif tirage < p0 + p1:
                xn = x - 1
            elif tirage < p0 + p1 + p2:
                yn = y + 1
            else:
                yn = y - 1

            # mur reflechissant : on reste sur place si on tape un obstacle
            if obs is not None and obs[xn, yn]:
                continue
            if grille[xn, yn] == 1:
                continue
            x = xn
            y = yn

    print(len(rayons), "collees sur", n_lancees, "lancees")
    return grille, np.array(rayons), np.array(pos)


# enleve les obstacles sur les bords et pres de la graine
def nettoyer(obs, r_libre=2):
    obs[:5, :] = False
    obs[-5:, :] = False
    obs[:, :5] = False
    obs[:, -5:] = False
    c = obs.shape[0] // 2
    x, y = np.indices(obs.shape)
    obs[(x - c) ** 2 + (y - c) ** 2 <= r_libre ** 2] = False
    return obs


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
    return np.polyfit(np.log(rgs), np.log(ns), 1)[0]


# trace agregat et obstacles
def dessiner(ax, grille, pos, obs, titre):
    if obs is not None:
        ax.imshow(np.where(obs, 0.6, 1.0).T, origin='lower', cmap='gray', vmin=0, vmax=1)
    ordre = np.ones(grille.shape) * np.nan
    for i in range(len(pos)):
        ordre[pos[i][0], pos[i][1]] = i
    ax.imshow(ordre.T, origin='lower', cmap='viridis')
    ax.set_title(titre)


# test de plusieurs densites d'obstacles
def etude_poreux():
    print("etude milieu poreux")
    densites = [0.0, 0.1, 0.2, 0.3, 0.35, 0.38]
    moy = []
    err = []
    taille = 241
    c = taille // 2
    x, y = np.indices((taille, taille))

    for d in densites:
        vals = []
        for k in range(3):
            np.random.seed(100 * k + 7)
            random.seed(k)
            obs = np.random.random((taille, taille)) < d
            obs[(x - c) ** 2 + (y - c) ** 2 > 80 ** 2] = False
            obs = nettoyer(obs, r_libre=3)
            _, _, pos = simu(taille, 1500, obs=obs, r_stop=78)
            vals.append(dim_rg(pos))
        moy.append(np.mean(vals))
        err.append(np.std(vals) / np.sqrt(3))
        print("densite", d, ": D =", moy[-1], "+-", err[-1])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(densites, moy, yerr=err, fmt='o-')
    ax.axvline(1 - 0.5927, color='gray', ls='--', label='seuil de percolation')
    ax.set_xlabel("densite d'obstacles")
    ax.set_ylabel('D (Rg)')
    ax.set_title('DLA dans un milieu poreux')
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/obstacles_poreux_dimension.png")
    plt.close()


if __name__ == "__main__":
    taille = 241
    c = taille // 2
    x, y = np.indices((taille, taille))
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    # rocher
    obs1 = np.zeros((taille, taille), dtype=bool)
    obs1[(x - (c + 35)) ** 2 + (y - c) ** 2 <= 12 ** 2] = True
    obs1 = nettoyer(obs1)
    g, r, p = simu(taille, 3000, obs=obs1)
    dessiner(axes[0, 0], g, p, obs1, 'rocher')

    # cage ouverte a droite
    obs2 = np.zeros((taille, taille), dtype=bool)
    grand = (np.abs(x - c) <= 27) & (np.abs(y - c) <= 27)
    petit = (np.abs(x - c) <= 25) & (np.abs(y - c) <= 25)
    obs2[grand & ~petit] = True
    obs2[(x > c + 25) & (np.abs(y - c) <= 3)] = False
    obs2 = nettoyer(obs2)
    g, r, p = simu(taille, 3000, obs=obs2)
    dessiner(axes[0, 1], g, p, obs2, 'cage ouverte')

    # mur avec fente + courant
    obs3 = np.zeros((taille, taille), dtype=bool)
    for xi in range(c + 20, c + 22):
        for yi in range(c - 60, c + 61):
            if abs(yi - c) > 3:
                obs3[xi, yi] = True
    obs3 = nettoyer(obs3)
    g, r, p = simu(taille, 3000, obs=obs3, courant=0.1, angle_deg=180)
    dessiner(axes[1, 0], g, p, obs3, 'mur avec fente + courant')

    # milieu poreux 25% (arret au bord du disque d'obstacles)
    np.random.seed(4)
    obs4 = np.random.random((taille, taille)) < 0.25
    obs4[(x - c) ** 2 + (y - c) ** 2 > 80 ** 2] = False
    obs4 = nettoyer(obs4, r_libre=3)
    g, r, p = simu(taille, 2000, obs=obs4, r_stop=78)
    print("milieu poreux 25% : D =", dim_rg(p))
    dessiner(axes[1, 1], g, p, obs4, "milieu poreux 25%")

    plt.tight_layout()
    plt.savefig("figures/obstacles.png")
    plt.show()

    etude_poreux()

