import os
import numpy as np
import random
import math
import matplotlib.pyplot as plt

#DLA en 3 DIMENSIONS sur un réseau cubique (6 voisins)
#l'article cite Meakin : D = 2.51 +- 0.06 en d = 3 (et montre, section III, que d - 2 <= D <= d)
#
#on teste aussi deux prédictions de la section IV de l'article :
#  - PROJECTION sur un plan : la densité projetée est sigma ~ R^(D-2). comme D > 2, sigma grandit avec la taille :
#    la projection devient "opaque", elle remplit le plan et sa dimension est 2 (et pas D)
#    (c'est pour ça qu'une photo d'un agrégat 3D de suie ne montre pas directement sa dimension fractale)
#  - COUPE par un plan : la fonction de corrélation garde le même exposant A = d - D = 3 - D dans la coupe,
#    donc la coupe a une dimension 2 - A = D - 1 ~ 1.5

#déplacements autorisés : les 6 directions du réseau cubique (pas de diagonale)
DIRECTIONS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

DOSSIER_FIGURES = "figures"


def chemin_figure(nom):
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    return os.path.join(DOSSIER_FIGURES, nom)


#############################################################################
#  PETITES FONCTIONS DE BASE
#############################################################################

def distance_au_centre(x, y, z, c):
    return math.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2)


def direction_aleatoire():
    #un point uniforme sur la sphère : on tire 3 gaussiennes et on normalise
    #pourquoi ça marche : la densité de (gx, gy, gz) est proportionnelle à exp(-(gx² + gy² + gz²)/2), elle ne
    #dépend que de la distance à l'origine donc toutes les directions sont équiprobables
    #ATTENTION piège classique : tirer deux angles theta et phi uniformes NE donne PAS un point uniforme
    #(les points s'accumulent aux pôles)
    gx = random.gauss(0, 1)
    gy = random.gauss(0, 1)
    gz = random.gauss(0, 1)
    norme = math.sqrt(gx * gx + gy * gy + gz * gz)
    return gx / norme, gy / norme, gz / norme


def position_injection(c, r_spawn):
    ux, uy, uz = direction_aleatoire()
    x = int(round(c + r_spawn * ux))
    y = int(round(c + r_spawn * uy))
    z = int(round(c + r_spawn * uz))
    return x, y, z


def touche_agregat(grid, x, y, z):
    for dx, dy, dz in DIRECTIONS:
        if grid[x + dx, y + dy, z + dz] == 1:
            return True
    return False


def saut_rapide(x, y, z, longueur):
    #même astuce qu'en 2D : la sortie d'une sphère pour un mouvement brownien parti du centre est uniforme
    ux, uy, uz = direction_aleatoire()
    return int(round(x + longueur * ux)), int(round(y + longueur * uy)), int(round(z + longueur * uz))


#############################################################################
#  UNE PARTICULE
#############################################################################

def lancer_une_particule(grid, c, rmax, r_spawn, r_kill):
    x, y, z = position_injection(c, r_spawn)
    while True:
        d = distance_au_centre(x, y, z, c)
        #en 3D la marche aléatoire n'est PAS récurrente (théorème de Pólya : elle a une probabilité ~ 0.66 de ne
        #jamais revenir) donc beaucoup de particules partent à l'infini : il faut bien les détruire à un moment
        #problème potentiel : la tuer à r_kill fini crée un petit biais, mais une particule partie à 20 r_spawn
        #a très peu de chances de revenir (proba ~ r_spawn / r_kill = 5% en 3D) et elle reviendrait
        #de façon presque uniforme
        if d > r_kill:
            return None
        longueur = d - rmax - 2
        if longueur >= 2:
            x, y, z = saut_rapide(x, y, z, longueur)
            continue
        if touche_agregat(grid, x, y, z):
            return x, y, z
        dx, dy, dz = DIRECTIONS[random.randrange(6)]
        x, y, z = x + dx, y + dy, z + dz


def simulator_3d(grid_size, n_particles, graine=None):
    if graine is not None:
        random.seed(graine)
    grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.int8)
    c = grid_size // 2
    grid[c, c, c] = 1
    positions = [(c, c, c)]
    rmax = 1.0
    n_lancees = 0
    while len(positions) - 1 < n_particles:
        r_spawn = rmax + 5.0
        r_kill = 20.0 * r_spawn
        if r_spawn + 3 >= c:
            print(f"arrêt : l'agrégat touche presque le bord de la grille ({len(positions) - 1} particules collées)")
            break
        n_lancees += 1
        resultat = lancer_une_particule(grid, c, rmax, r_spawn, r_kill)
        if resultat is None:
            continue
        x, y, z = resultat
        grid[x, y, z] = 1
        positions.append((x, y, z))
        rmax = max(rmax, distance_au_centre(x, y, z, c))
    print(f"{len(positions) - 1} particules collées pour {n_lancees} lancées (en 3D beaucoup partent à l'infini)")
    return grid, np.array(positions)


#############################################################################
#  MESURES
#############################################################################

def ajuster(x, y, x_min, x_max):
    garder = (x >= x_min) & (x <= x_max) & (y > 0)
    coeffs = np.polyfit(np.log(x[garder]), np.log(y[garder]), 1)
    return coeffs[0], np.exp(coeffs[1])


def dimension_rayon_giration(positions, n_min=100):
    #n ~ Rg^D pendant la croissance (même chose qu'en 2D avec une coordonnée de plus)
    p = positions.astype(float)
    n = np.arange(1, len(p) + 1)[:, None]
    moyenne = np.cumsum(p, axis=0) / n
    moyenne_carres = np.cumsum(p * p, axis=0) / n
    rg = np.sqrt((moyenne_carres - moyenne ** 2).sum(axis=1))
    garder = n[:, 0] >= n_min
    coeffs = np.polyfit(np.log(rg[garder]), np.log(n[garder, 0]), 1)
    return coeffs[0], n[:, 0], rg


def masse_rayon(distances, r_min, r_max):
    #N(r) = nombre de points à une distance <= r ~ r^D
    rayons = np.logspace(np.log10(r_min), np.log10(r_max), 15)
    N = np.array([np.sum(distances <= r) for r in rayons])
    pente, prefacteur = ajuster(rayons, N, r_min, r_max)
    return pente, rayons, N


def box_counting_2d(image):
    #nombre de boîtes de côté s qui contiennent au moins un point ~ s^(-D)
    xs, ys = np.nonzero(image)
    x0, y0 = xs.min(), ys.min()
    cote = max(xs.max() - x0, ys.max() - y0) + 1
    tailles = []
    n_boites = []
    s = 1
    while s <= cote / 4:
        boites = set(zip(((xs - x0) // s).tolist(), ((ys - y0) // s).tolist()))
        tailles.append(s)
        n_boites.append(len(boites))
        s = s * 2
    pente, prefacteur = ajuster(np.array(tailles, float), np.array(n_boites, float), 1, cote)
    return -pente


if __name__ == "__main__":
    grid_size = 201
    n_particles = 20000
    grid, positions = simulator_3d(grid_size, n_particles, graine=1)
    c = grid_size // 2
    distances = np.sqrt(((positions - c) ** 2).sum(axis=1))
    rmax = distances.max()

    D_rg, n, rg = dimension_rayon_giration(positions)
    D_mr, rayons, N = masse_rayon(distances, 3, rmax / 2)
    print(f"dimension 3D : rayon de giration D = {D_rg:.2f}, masse-rayon D = {D_mr:.2f}   (Meakin : 2.51 +- 0.06)")
    print(f"bornes de l'article : d - 2 = 1 <= D <= d = 3")

    #projection sur le plan (x, y) : on "écrase" l'axe z
    #prédiction de l'article : densité projetée sigma ~ R^(D-2). pour la tester on regarde l'agrégat à différents
    #moments de sa croissance (les positions sont dans l'ordre d'arrivée, donc les n premières particules forment
    #l'agrégat tel qu'il était quand il avait n particules) et on mesure, dans le disque de rayon R/2 :
    #  - sigma = nombre moyen de particules par colonne (x, y)
    #  - la fraction du disque couverte par la projection
    #problème potentiel : le box-counting de la projection ne marche pas bien ici (on trouve ~ 1.75) parce que la
    #projection d'un agrégat fini a encore des trous à petite échelle : elle devient opaque seulement quand
    #sigma >> 1, c'est-à-dire pour des agrégats beaucoup plus grands (sigma ne grandit que comme R^0.5)
    tailles = [500, 1000, 2000, 5000, 10000, len(positions)]
    sigmas = []
    couvertures = []
    rayons_n = []
    x, y = np.indices((grid_size, grid_size))
    for n_part in tailles:
        premieres = positions[:n_part]
        R = np.sqrt(((premieres - c) ** 2).sum(axis=1)).max()
        colonnes = np.zeros((grid_size, grid_size))
        np.add.at(colonnes, (premieres[:, 0], premieres[:, 1]), 1)
        disque_central = (x - c) ** 2 + (y - c) ** 2 <= (R / 2) ** 2
        sigmas.append(colonnes[disque_central].mean())
        couvertures.append((colonnes[disque_central] > 0).mean())
        rayons_n.append(R)
        print(f"n = {n_part:6d} : R = {R:5.1f}, sigma = {sigmas[-1]:.2f} particules par colonne,"
              f" projection couvre {100 * couvertures[-1]:.0f} % du disque R/2")
    pente_sigma, prefacteur_sigma = ajuster(np.array(rayons_n), np.array(sigmas), 0, 1e9)
    print(f"sigma ~ R^{pente_sigma:.2f}   (attendu : D - 2 = {D_rg - 2:.2f})")
    projection = grid.max(axis=2)

    #coupe : une tranche d'épaisseur 5 autour de z = c. dans la tranche on compte les points par distance DANS le plan
    #problème potentiel : une tranche de 1 seule maille contient trop peu de points pour un ajustement propre,
    #avec une épaisseur h on mesure N_tranche(r) ~ h r^(D-1) tant que r >> h
    epaisseur = 5
    dans_tranche = np.abs(positions[:, 2] - c) <= epaisseur // 2
    points_tranche = positions[dans_tranche]
    distances_plan = np.sqrt(((points_tranche[:, :2] - c) ** 2).sum(axis=1))
    D_coupe, rayons_coupe, N_coupe = masse_rayon(distances_plan, 8, rmax / 2)
    print(f"coupe (tranche de {epaisseur} mailles, {dans_tranche.sum()} points) : dimension = {D_coupe:.2f}"
          f"   (attendu : D - 1 = {D_rg - 1:.2f})")

    fig = plt.figure(figsize=(18, 10))
    #1) l'agrégat en 3D
    ax = fig.add_subplot(2, 3, 1, projection='3d')
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], c=np.arange(len(positions)), s=0.5, cmap='viridis')
    ax.set_title(f'DLA 3D, {len(positions)} particules')
    #2) projection
    ax = fig.add_subplot(2, 3, 2)
    ax.imshow(projection.T, origin='lower', cmap='binary', interpolation='nearest')
    ax.set_xlim(c - rmax, c + rmax)
    ax.set_ylim(c - rmax, c + rmax)
    ax.set_title(f'projection sur (x, y) : couvre {100 * couvertures[-1]:.0f} % du disque R/2')
    #3) coupe
    ax = fig.add_subplot(2, 3, 3)
    ax.plot(points_tranche[:, 0], points_tranche[:, 1], 's', ms=1.5, color='k')
    ax.set_aspect('equal')
    ax.set_xlim(c - rmax, c + rmax)
    ax.set_ylim(c - rmax, c + rmax)
    ax.set_title(f'coupe |z - c| <= {epaisseur // 2} : dimension {D_coupe:.2f}')
    #4) rayon de giration
    ax = fig.add_subplot(2, 3, 4)
    ax.loglog(rg[1:], n[1:])
    ax.loglog(rg[100:], n[100:][-1] * (rg[100:] / rg[-1]) ** D_rg, 'r--', label=f'pente {D_rg:.2f}')
    ax.set_xlabel('Rg')
    ax.set_ylabel('n')
    ax.legend()
    ax.set_title('rayon de giration')
    #5) masse-rayon 3D et coupe
    ax = fig.add_subplot(2, 3, 5)
    ax.loglog(rayons, N, 'o', label=f'3D : pente {D_mr:.2f}')
    ax.loglog(rayons_coupe, N_coupe, 's', label=f'coupe : pente {D_coupe:.2f}')
    ax.loglog(rayons_n, sigmas, '^', label=f'sigma projetée(R) : pente {pente_sigma:.2f}')
    ax.set_xlabel('r')
    ax.set_ylabel('N(r)  ou  sigma(R)')
    ax.legend()
    ax.set_title('masse-rayon, coupe et projection')
    #6) D en fonction de d (figure 9 de l'article)
    ax = fig.add_subplot(2, 3, 6)
    d = np.array([1, 2, 3, 4])
    ax.plot(d, d, 'k:', label='D = d')
    ax.plot(d, d - 2, 'k--', label='D = d - 2')
    #1.69 : valeur trouvée en 2D par analyse_dla.py (rayon de giration, 6 agrégats)
    ax.plot([2, 3], [1.69, D_rg], 'o-', label='DLA (nos simulations)')
    ax.set_xlabel('dimension de l\'espace d')
    ax.set_ylabel('D')
    ax.legend()
    ax.set_title('figure 9 de l\'article')
    plt.tight_layout()
    plt.savefig(chemin_figure("dla_3d.png"), dpi=120)
    plt.show()
