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



if __name__ == "__main__":
    g, phi = simu_gel(60, 10)
    print("fraction au gel :", phi)
