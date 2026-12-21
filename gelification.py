import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.ndimage import label #pour pas passer par parcours


# test si un amas traverse la boite
def y_a_gel(grille):
    amas, _ = label(grille)
    g = set(amas[0, :].tolist())
    d = set(amas[-1, :].tolist())
    b = set(amas[:, 0].tolist())
    h = set(amas[:, -1].tolist())
    trav = (g & d) | (b & h)
    trav.discard(0)
    return len(trav) > 0


# modele A : particules lachees une par une (marche pas a pas)
def simu_gel(L, n_germes):
    grille = np.zeros((L, L))
    for _ in range(n_germes):
        while True:
            x = random.randint(0, L - 1)
            y = random.randint(0, L - 1)
            if grille[x, y] == 0:
                grille[x, y] = 1
                break

    n_aj = 0
    while True:
        # case vide de depart
        while True:
            x = random.randint(0, L - 1)
            y = random.randint(0, L - 1)
            if grille[x, y] == 0:
                break

        while True:
            # test si un voisin est occupe
            colle = False
            if x + 1 < L and grille[x + 1, y] == 1:
                colle = True
            if x - 1 >= 0 and grille[x - 1, y] == 1:
                colle = True
            if y + 1 < L and grille[x, y + 1] == 1:
                colle = True
            if y - 1 >= 0 and grille[x, y - 1] == 1:
                colle = True
            if colle:
                grille[x, y] = 1
                n_aj = n_aj + 1
                break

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
            if xn < 0 or xn >= L or yn < 0 or yn >= L:
                continue
            x = xn
            y = yn

        if n_aj % 20 == 0 and y_a_gel(grille):
            break

    return grille, grille.sum() / L ** 2


# modele B : tous les monomeres diffusent en meme temps (boucle simple)
def simu_simultanee(L, n_germes, c_tot):
    grille = np.zeros((L, L))
    for _ in range(n_germes):
        while True:
            x = random.randint(0, L - 1)
            y = random.randint(0, L - 1)
            if grille[x, y] == 0:
                grille[x, y] = 1
                break

    n_mono = int((c_tot - n_germes / L ** 2) * L * L)
    marcheurs = []
    while len(marcheurs) < n_mono:
        x = random.randint(0, L - 1)
        y = random.randint(0, L - 1)
        if grille[x, y] == 0:
            marcheurs.append((x, y))

    while len(marcheurs) > 0:
        nouveaux = []
        for x, y in marcheurs:
            if grille[x, y] == 1:
                # un autre marcheur vient de se coller ici, on le remet sur une case voisine vide
                libres = []
                if x + 1 < L and grille[x + 1, y] == 0:
                    libres.append((x + 1, y))
                if x - 1 >= 0 and grille[x - 1, y] == 0:
                    libres.append((x - 1, y))
                if y + 1 < L and grille[x, y + 1] == 0:
                    libres.append((x, y + 1))
                if y - 1 >= 0 and grille[x, y - 1] == 0:
                    libres.append((x, y - 1))
                if len(libres) > 0:
                    x, y = libres[random.randint(0, len(libres) - 1)]
                else:
                    continue

            # si un voisin est occupe, il colle
            colle = False
            if x + 1 < L and grille[x + 1, y] == 1:
                colle = True
            if x - 1 >= 0 and grille[x - 1, y] == 1:
                colle = True
            if y + 1 < L and grille[x, y + 1] == 1:
                colle = True
            if y - 1 >= 0 and grille[x, y - 1] == 1:
                colle = True
            if colle:
                grille[x, y] = 1
                continue

            # sinon il fait un pas aleatoire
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
            if xn < 0 or xn >= L or yn < 0 or yn >= L:
                nouveaux.append((x, y))
            elif grille[xn, yn] == 1:
                nouveaux.append((x, y))
            else:
                nouveaux.append((xn, yn))

        marcheurs = nouveaux

    return grille


if __name__ == "__main__":
    L = 100
    liste_germes = [3, 6, 12, 25, 50, 100]
    c0s = []
    c_moy = []
    c_err = []
    ex_A = None

    print("modele A : un par un")
    for ng in liste_germes:
        vals = []
        for k in range(3):
            random.seed(1000 * ng + k)
            g, cg = simu_gel(L, ng)
            vals.append(cg)
            if ng == 25 and k == 0:
                ex_A = g
        c0 = ng / L ** 2
        c0s.append(c0)
        c_moy.append(np.mean(vals))
        c_err.append(np.std(vals) / np.sqrt(3))
        print(ng, "germes : c0 =", c0, "c_gel =", c_moy[-1])

    c0s = np.array(c0s)
    c_moy = np.array(c_moy)
    coeffs = np.polyfit(np.log(c0s), np.log(c_moy), 1)
    print("pente =", coeffs[0], "article = 0.145")

    print("modele B : tous ensemble")
    ex_B = None
    for ng in [6, 25, 100]:
        random.seed(ng)
        g = simu_simultanee(L, ng, 0.3)
        _, n_amas = label(g)
        print(ng, "germes :", n_amas, "amas, gel =", y_a_gel(g))
        if ng == 25:
            ex_B = g

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, g, titre in [(axes[0], ex_A, 'A : un par un'), (axes[1], ex_B, 'B : tous ensemble')]:
        amas, n_amas = label(g)
        img = (amas % 20 + 1).astype(float)
        img[amas == 0] = np.nan
        ax.imshow(img.T, origin='lower', cmap='tab20')
        ax.set_title(titre)
        ax.set_xticks([])
        ax.set_yticks([])

    axes[2].errorbar(c0s, c_moy, yerr=c_err, fmt='o', label='modele A')
    axes[2].plot(c0s, np.exp(coeffs[1]) * c0s ** coeffs[0], 'r-', label='fit')
    axes[2].plot(c0s, c_moy[3] * (c0s / c0s[3]) ** 0.145, 'k--', label='pente 0.145')
    axes[2].set_xscale('log')
    axes[2].set_yscale('log')
    axes[2].set_xlabel('c0')
    axes[2].set_ylabel('c_gel')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("figures/gelification.png")
    plt.show()

