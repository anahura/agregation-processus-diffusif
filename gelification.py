import os
import numpy as np
import random
import math
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt, label

#GÉLIFICATION (fin de la section IV de l'article)
#on met n_germes graines au hasard dans une boîte, donc une concentration de germes c0 = n_germes / L².
#chaque agrégat grandit par DLA. le gel apparaît quand les agrégats se touchent et forment un amas qui traverse
#toute la boîte. la question : quelle est alors la concentration totale de particules c_gel ?
#
#raisonnement de l'article (équation 36) :
#  - les agrégats se touchent quand leur rayon R est de l'ordre de la distance entre germes : c0 R^d ~ 1
#    donc R ~ c0^(-1/d)
#  - chaque agrégat contient N(R) ~ R^D particules, donc la concentration est c ~ N(R) / R^d = R^(D-d)
#  - en remplaçant : c_gel ~ c0^((d-D)/d) = c0^(1 - D/d)
#  en 2D avec D = 1.71 : c_gel ~ c0^0.145. comme l'exposant est positif, MOINS il y a de germes, MOINS il faut
#  de matière pour faire un gel : on peut faire un gel aussi peu dense qu'on veut (pour un objet compact D = d,
#  l'exposant serait 0 : il faudrait toujours remplir tout l'espace)
#
#on compare DEUX façons de fournir les monomères, et c'est là que tout se joue :
#
#MODÈLE A (séquentiel) : on lâche les monomères UN PAR UN à une position uniforme dans la boîte, chacun marche
#  jusqu'à coller, puis on lâche le suivant. c'était notre première idée. problème : quand l'agrégat est déjà grand,
#  un monomère peut apparaître dans un de ses fjords et le remplir. les fjords se remplissent, les agrégats
#  deviennent compacts à grande échelle (D effectif proche de 2) et l'exposant mesuré est bien plus petit que 0.145
#
#MODÈLE B (simultané) : tous les monomères sont là dès le début et diffusent EN MÊME TEMPS (c'est la vraie
#  physique d'une solution). ceux qui sont près d'un germe collent tôt, ceux qui sont loin arrivent tard : une zone
#  appauvrie se forme autour de chaque agrégat, et la structure DLA est préservée. MAIS on observe alors que deux
#  agrégats voisins s'écrantent mutuellement : la région entre eux est vidée de ses monomères (ils collent sur l'un
#  ou l'autre avant d'atteindre le milieu) et les agrégats ne se touchent presque jamais. il n'y a quasiment pas
#  de gel même à forte concentration
#
#conclusion honnête : l'argument de l'article suppose implicitement que les agrégats s'interpénètrent quand
#c0 R^d ~ 1. avec des agrégats FIXES qui grandissent par DLA, ce n'est pas ce qui se passe. dans un vrai gel les
#agrégats eux-mêmes diffusent et se collent entre eux (agrégation amas-amas, "DLCA", Meakin et Kolb-Botet-Jullien
#1983), ce qui sort de ce qu'on simule ici
#
#problème potentiel commun : la boîte est petite et ses bords sont des murs (les particules rebondissent).
#pour très peu de germes, un seul agrégat peut toucher deux murs opposés sans rencontrer les autres

#déplacements autorisés : haut, bas, gauche, droite (pas de diagonale)
DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

DOSSIER_FIGURES = "figures"


def chemin_figure(nom):
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    return os.path.join(DOSSIER_FIGURES, nom)


#############################################################################
#  PETITES FONCTIONS DE BASE
#############################################################################

def touche_agregat(grid, x, y):
    L = grid.shape[0]
    for dx, dy in DIRECTIONS:
        xv = x + dx
        yv = y + dy
        if 0 <= xv < L and 0 <= yv < L and grid[xv, yv] == 1:
            return True
    return False


def distance_aux_murs(x, y, L):
    return min(x, y, L - 1 - x, L - 1 - y)


def distance_a_l_agregat(x, y, carte, nouvelles):
    #la carte des distances (scipy) n'est recalculée que de temps en temps (c'est elle qui coûte cher)
    #entre deux calculs, des particules ont été ajoutées : la vraie distance peut être PLUS PETITE que celle de la
    #carte. on corrige en regardant aussi la distance à chacune des particules ajoutées depuis (liste "nouvelles")
    #sans cette correction, une particule pourrait sauter par-dessus une particule toute neuve
    d = carte[x, y]
    for (xn, yn) in nouvelles:
        dn = math.sqrt((x - xn) ** 2 + (y - yn) ** 2)
        if dn < d:
            d = dn
    return d


def calculer_carte(grid):
    #distance de chaque case à la case occupée la plus proche
    return distance_transform_edt(grid == 0)


def position_de_depart(grid):
    #une case vide tirée uniformément dans la boîte
    L = grid.shape[0]
    while True:
        x = random.randrange(L)
        y = random.randrange(L)
        if grid[x, y] == 0:
            return x, y


def lancer_une_particule(grid, carte, nouvelles):
    L = grid.shape[0]
    x, y = position_de_depart(grid)
    while True:
        #saut rapide si on est loin de l'agrégat ET des murs (le disque du saut doit rester dans la boîte)
        longueur = min(distance_a_l_agregat(x, y, carte, nouvelles) - 2, distance_aux_murs(x, y, L) - 1)
        if longueur >= 2:
            theta = random.uniform(0, 2 * math.pi)
            x = int(round(x + longueur * math.cos(theta)))
            y = int(round(y + longueur * math.sin(theta)))
            continue
        if touche_agregat(grid, x, y):
            return x, y
        dx, dy = DIRECTIONS[random.randrange(4)]
        x_new = x + dx
        y_new = y + dy
        #murs : le pas qui sortirait de la boîte est refusé
        if x_new < 0 or x_new >= L or y_new < 0 or y_new >= L:
            continue
        x, y = x_new, y_new


def il_y_a_un_gel(grid):
    #on numérote les amas connectés (4 voisins) avec scipy.ndimage.label
    #gel = un amas touche à la fois le mur de gauche et celui de droite, ou le mur du haut et celui du bas
    amas, n_amas = label(grid)
    gauche = set(amas[0, :].tolist())
    droite = set(amas[-1, :].tolist())
    bas = set(amas[:, 0].tolist())
    haut = set(amas[:, -1].tolist())
    traversants = (gauche & droite) | (bas & haut)
    traversants.discard(0)
    return len(traversants) > 0


#############################################################################
#  UNE SIMULATION
#############################################################################

def simulation_gel(L, n_germes, graine=None, recalcul_carte=50, test_gel=20):
    if graine is not None:
        random.seed(graine)
    grid = np.zeros((L, L), dtype=np.int8)
    #germes au hasard
    for i in range(n_germes):
        x, y = position_de_depart(grid)
        grid[x, y] = 1
    carte = calculer_carte(grid)
    nouvelles = []
    n_ajoutees = 0
    while True:
        x, y = lancer_une_particule(grid, carte, nouvelles)
        grid[x, y] = 1
        nouvelles.append((x, y))
        n_ajoutees += 1
        if len(nouvelles) >= recalcul_carte:
            carte = calculer_carte(grid)
            nouvelles = []
        if n_ajoutees % test_gel == 0 and il_y_a_un_gel(grid):
            break
    c_gel = grid.sum() / L ** 2
    return grid, c_gel


#############################################################################
#  MODÈLE B : TOUS LES MONOMÈRES EN MÊME TEMPS
#############################################################################

DX = np.array([1, -1, 0, 0])
DY = np.array([0, 0, 1, -1])


def voisins_occupes(grid):
    #pour chaque case : True si au moins un des 4 voisins est occupé
    #np.pad rajoute une bordure de zéros pour ne pas sortir du tableau
    p = np.pad(grid, 1)
    return (p[2:, 1:-1] | p[:-2, 1:-1] | p[1:-1, 2:] | p[1:-1, :-2]) == 1


def simulation_simultanee(L, n_germes, c_totale, graine=None):
    #on fait avancer TOUS les marcheurs d'un pas à la fois, avec des tableaux numpy (sinon ce serait trop lent)
    #wx[i], wy[i] = position du marcheur numéro i
    generateur = np.random.default_rng(graine)
    grid = np.zeros((L, L), dtype=np.int8)
    germes = generateur.choice(L * L, n_germes, replace=False)
    grid.flat[germes] = 1
    n_monomeres = int(round((c_totale - n_germes / L ** 2) * L * L))
    #départ uniforme sur les cases vides (deux marcheurs peuvent partir de la même case : ils ne se voient pas)
    cases_vides = np.flatnonzero(grid.ravel() == 0)
    depart = generateur.choice(cases_vides, n_monomeres)
    wx = depart // L
    wy = depart % L
    while len(wx) > 0:
        #1) les marcheurs à côté de l'agrégat collent
        voisins = voisins_occupes(grid)
        collent = voisins[wx, wy] & (grid[wx, wy] == 0)
        if collent.any():
            #ATTENTION si deux marcheurs collent sur la MÊME case au même pas, un seul peut l'occuper.
            #(dans un premier essai on les faisait coller tous les deux sur une seule case : on perdait ~10% de
            #la masse). on garde le premier de chaque case, les autres continuent à marcher
            numeros = np.flatnonzero(collent)
            cases = wx[numeros] * L + wy[numeros]
            cases_uniques, premier = np.unique(cases, return_index=True)
            gagnants = numeros[premier]
            grid.flat[cases_uniques] = 1
            garder = np.ones(len(wx), dtype=bool)
            garder[gagnants] = False
            #les perdants sont maintenant sur une case occupée. on les pose sur une case voisine vide (qui touche
            #forcément l'agrégat, donc ils colleront au pas suivant)
            #ATTENTION bug rencontré : si on les laisse sur place, un perdant dont les 4 voisins sont pleins ne
            #peut plus jamais bouger et la boucle ne s'arrête jamais
            perdants = np.setdiff1d(numeros, gagnants)
            for i in perdants:
                cases_libres = []
                for dx, dy in DIRECTIONS:
                    xv = wx[i] + dx
                    yv = wy[i] + dy
                    if 0 <= xv < L and 0 <= yv < L and grid[xv, yv] == 0:
                        cases_libres.append((xv, yv))
                if len(cases_libres) > 0:
                    wx[i], wy[i] = cases_libres[generateur.integers(len(cases_libres))]
                else:
                    #complètement entouré : on ne peut pas le placer, on le retire (perte de masse, très rare)
                    garder[i] = False
            wx = wx[garder]
            wy = wy[garder]
        #2) les autres font un pas ; refusé s'il sort de la boîte ou rentre dans l'agrégat
        direction = generateur.integers(0, 4, len(wx))
        nx = wx + DX[direction]
        ny = wy + DY[direction]
        dehors = (nx < 0) | (nx >= L) | (ny < 0) | (ny >= L)
        nx = np.where(dehors, wx, nx)
        ny = np.where(dehors, wy, ny)
        dans_agregat = grid[nx, ny] == 1
        wx = np.where(dans_agregat, wx, nx)
        wy = np.where(dans_agregat, wy, ny)
    return grid


#############################################################################
#  PROGRAMME PRINCIPAL
#############################################################################

if __name__ == "__main__":
    L = 150
    liste_n_germes = [3, 6, 12, 25, 50, 100, 200]
    n_tirages = 3

    print("===== modèle A : monomères lâchés un par un =====")
    c0_liste = []
    c_gel_moyen = []
    c_gel_erreur = []
    exemple_A = None
    for n_germes in liste_n_germes:
        valeurs = []
        for tirage in range(n_tirages):
            grid, c_gel = simulation_gel(L, n_germes, graine=1000 * n_germes + tirage)
            valeurs.append(c_gel)
            if n_germes == 25 and tirage == 0:
                exemple_A = grid
        c0 = n_germes / L ** 2
        c0_liste.append(c0)
        c_gel_moyen.append(np.mean(valeurs))
        c_gel_erreur.append(np.std(valeurs, ddof=1) / math.sqrt(n_tirages))
        print(f"{n_germes:4d} germes : c0 = {c0:.1e}, c_gel = {np.mean(valeurs):.3f} +- {c_gel_erreur[-1]:.3f}")
    c0_liste = np.array(c0_liste)
    c_gel_moyen = np.array(c_gel_moyen)
    coeffs = np.polyfit(np.log(c0_liste), np.log(c_gel_moyen), 1)
    print(f"c_gel ~ c0^{coeffs[0]:.3f}   (article avec D = 1.71 : 1 - D/2 = {1 - 1.71 / 2:.3f})")
    print(f"=> dimension effective D = 2 (1 - pente) = {2 * (1 - coeffs[0]):.2f} : les agrégats sont presque compacts")

    print("\n===== modèle B : tous les monomères en même temps (c = 0.3) =====")
    n_amas_B = []
    exemple_B = None
    for n_germes in [6, 25, 100]:
        grid = simulation_simultanee(L, n_germes, 0.3, graine=n_germes)
        amas, n_amas = label(grid)
        n_amas_B.append((n_germes, n_amas))
        print(f"{n_germes:4d} germes : {n_amas} amas séparés à la fin (masse totale {grid.sum() / L ** 2:.3f}),"
              f" gel : {il_y_a_un_gel(grid)}")
        if n_germes == 25:
            exemple_B = grid

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, grid, titre in [(axes[0], exemple_A, 'A : un par un, 25 germes, au gel'),
                            (axes[1], exemple_B, 'B : tous en même temps, 25 germes, c = 0.3')]:
        amas, n_amas = label(grid)
        image = (amas % 20 + 1).astype(float)
        image[amas == 0] = np.nan
        ax.imshow(image.T, origin='lower', cmap='tab20', interpolation='nearest')
        ax.set_title(f'{titre}\n{n_amas} amas (une couleur par amas)')
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[2]
    ax.errorbar(c0_liste, c_gel_moyen, yerr=c_gel_erreur, fmt='o', label='modèle A')
    ax.plot(c0_liste, np.exp(coeffs[1]) * c0_liste ** coeffs[0], 'r-', label=f'pente {coeffs[0]:.3f}')
    ax.plot(c0_liste, c_gel_moyen[3] * (c0_liste / c0_liste[3]) ** 0.145, 'k--', label='pente 0.145 (article)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('concentration de germes c0')
    ax.set_ylabel('concentration au gel c_gel')
    ax.legend()
    ax.set_title('gélification, modèle A')
    plt.tight_layout()
    plt.savefig(chemin_figure("gelification.png"), dpi=120)
    plt.show()
