import numpy as np
import random
import matplotlib.pyplot as plt


# simulation dla en 3d
def simu_3d(taille, n_part):
    grille = np.zeros((taille, taille, taille))
    c = taille // 2
    grille[c, c, c] = 1
    pos = []
    pos.append((c, c, c))
    rmax = 1.0
    n_lancees = 0

    while len(pos) - 1 < n_part:
        r_spawn = rmax + 5.0
        r_kill = 20.0 * r_spawn

        if r_spawn + 3 >= c:
            print("arret proche du bord :", len(pos) - 1, "collees")
            break

        n_lancees = n_lancees + 1

        # depart uniforme sur la sphere (3 gaussiennes normalisees)
        gx = random.gauss(0, 1)
        gy = random.gauss(0, 1)
        gz = random.gauss(0, 1)
        norme = np.sqrt(gx * gx + gy * gy + gz * gz)
        x = int(c + r_spawn * gx / norme)
        y = int(c + r_spawn * gy / norme)
        z = int(c + r_spawn * gz / norme)

        while True:
            d = np.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2)
            if d > r_kill:
                break

            # grand saut en 3d
            longueur = d - rmax - 2
            if longueur >= 2:
                gx = random.gauss(0, 1)
                gy = random.gauss(0, 1)
                gz = random.gauss(0, 1)
                norme = np.sqrt(gx * gx + gy * gy + gz * gz)
                x = int(x + longueur * gx / norme)
                y = int(y + longueur * gy / norme)
                z = int(z + longueur * gz / norme)
                continue

            if x < 1 or x >= taille - 1 or y < 1 or y >= taille - 1 or z < 1 or z >= taille - 1:
                break

            # test des 6 voisins
            if (grille[x + 1, y, z] == 1 or grille[x - 1, y, z] == 1 or
                grille[x, y + 1, z] == 1 or grille[x, y - 1, z] == 1 or
                grille[x, y, z + 1] == 1 or grille[x, y, z - 1] == 1):
                grille[x, y, z] = 1
                pos.append((x, y, z))
                r = np.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2)
                if r > rmax:
                    rmax = r
                break

            # pas aleatoire sur les 6 directions
            choix = random.randint(0, 5)
            if choix == 0:
                x = x + 1
            elif choix == 1:
                x = x - 1
            elif choix == 2:
                y = y + 1
            elif choix == 3:
                y = y - 1
            elif choix == 4:
                z = z + 1
            else:
                z = z - 1

    print(len(pos) - 1, "collees sur", n_lancees, "lancees")
    return grille, np.array(pos)


# dimension par rayon de giration en 3d
def dim_rg(pos):
    x = pos[:, 0].astype(float)
    y = pos[:, 1].astype(float)
    z = pos[:, 2].astype(float)
    sx = 0.0
    sy = 0.0
    sz = 0.0
    sx2 = 0.0
    sy2 = 0.0
    sz2 = 0.0
    ns = []
    rgs = []
    for i in range(len(x)):
        sx = sx + x[i]
        sy = sy + y[i]
        sz = sz + z[i]
        sx2 = sx2 + x[i] ** 2
        sy2 = sy2 + y[i] ** 2
        sz2 = sz2 + z[i] ** 2
        n = i + 1
        mx = sx / n
        my = sy / n
        mz = sz / n
        rg = np.sqrt(sx2 / n - mx ** 2 + sy2 / n - my ** 2 + sz2 / n - mz ** 2)
        ns.append(n)
        rgs.append(rg)
    n_arr = np.array(ns)
    rg_arr = np.array(rgs)
    mask = n_arr >= 100
    coeffs = np.polyfit(np.log(rg_arr[mask]), np.log(n_arr[mask]), 1)
    return coeffs[0], n_arr, rg_arr


# dimension masse-rayon
def dim_masse(distances, rmin, rmax):
    rs = np.logspace(np.log10(rmin), np.log10(rmax), 15)
    N = []
    for r in rs:
        N.append(np.sum(distances <= r))
    N = np.array(N)
    mask = N > 0
    coeffs = np.polyfit(np.log(rs[mask]), np.log(N[mask]), 1)
    return coeffs[0], rs, N


if __name__ == "__main__": #pour execution
    taille = 201
    grille, pos = simu_3d(taille, 20000)
    c = taille // 2
    distances = np.sqrt((pos[:, 0] - c) ** 2 + (pos[:, 1] - c) ** 2 + (pos[:, 2] - c) ** 2)
    rmax = distances.max()

    D_rg, n, rg = dim_rg(pos)
    D_mr, rs, N = dim_masse(distances, 3, rmax / 2)
    print("D (Rg) :", D_rg)
    print("D (masse-rayon) :", D_mr)
    print("attendu en 3D : environ 2.51")

    # projection sur (x, y)
    tailles_n = [500, 1000, 2000, 5000, 10000, len(pos)]
    sigmas = []
    couv = []
    rayons_n = []
    x, y = np.indices((taille, taille))
    for k in tailles_n:
        prem = pos[:k]
        R = np.sqrt((prem[:, 0] - c) ** 2 + (prem[:, 1] - c) ** 2 + (prem[:, 2] - c) ** 2).max()
        col = np.zeros((taille, taille))
        for i in range(len(prem)):
            col[prem[i][0], prem[i][1]] = col[prem[i][0], prem[i][1]] + 1
        disque = (x - c) ** 2 + (y - c) ** 2 <= (R / 2) ** 2
        sigmas.append(col[disque].mean())
        couv.append((col[disque] > 0).mean())
        rayons_n.append(R)
        print("n =", k, "R =", R, "sigma =", sigmas[-1])
    pente_sigma = np.polyfit(np.log(rayons_n), np.log(sigmas), 1)[0]
    print("pente sigma :", pente_sigma, "attendu :", D_rg - 2)
    proj = grille.max(axis=2)

    # coupe (tranche d'epaisseur 5)
    tranche = pos[np.abs(pos[:, 2] - c) <= 2]
    d_plan = np.sqrt((tranche[:, 0] - c) ** 2 + (tranche[:, 1] - c) ** 2)
    D_coupe, rs_c, N_c = dim_masse(d_plan, 8, rmax / 2)
    print("D coupe :", D_coupe, "attendu :", D_rg - 1)

    fig = plt.figure(figsize=(18, 10))
    ax = fig.add_subplot(2, 3, 1, projection='3d')
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=np.arange(len(pos)), s=0.5, cmap='viridis')
    ax.set_title("DLA 3D")

    ax = fig.add_subplot(2, 3, 2)
    ax.imshow(proj.T, origin='lower', cmap='binary')
    ax.set_xlim(c - rmax, c + rmax)
    ax.set_ylim(c - rmax, c + rmax)
    ax.set_title("projection")

    ax = fig.add_subplot(2, 3, 3)
    ax.plot(tranche[:, 0], tranche[:, 1], 's', ms=1.5, color='k')
    ax.set_aspect('equal')
    ax.set_xlim(c - rmax, c + rmax)
    ax.set_ylim(c - rmax, c + rmax)
    ax.set_title("coupe")

    ax = fig.add_subplot(2, 3, 4)
    ax.loglog(rg[1:], n[1:])
    ax.loglog(rg[100:], n[100:][-1] * (rg[100:] / rg[-1]) ** D_rg, 'r--', label='fit')
    ax.set_xlabel('Rg')
    ax.set_ylabel('n')
    ax.legend()
    ax.set_title('rayon de giration')

    ax = fig.add_subplot(2, 3, 5)
    ax.loglog(rs, N, 'o', label='3D')
    ax.loglog(rs_c, N_c, 's', label='coupe')
    ax.loglog(rayons_n, sigmas, '^', label='sigma')
    ax.set_xlabel('r')
    ax.set_ylabel('N(r) ou sigma')
    ax.legend()
    ax.set_title('lois de puissance')

    ax = fig.add_subplot(2, 3, 6)
    d = np.array([1, 2, 3, 4])
    ax.plot(d, d, 'k:', label='D = d')
    ax.plot(d, d - 2, 'k--', label='D = d - 2')
    ax.plot([2, 3], [1.69, D_rg], 'o-', label='nos simus')
    ax.set_xlabel('d')
    ax.set_ylabel('D')
    ax.legend()
    ax.set_title('fig 9')

    plt.tight_layout()
    plt.savefig("figures/dla_3d.png")
    plt.show()

