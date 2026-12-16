import numpy as np
import random
import math
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

#même modèle que premier_code.py et code_courant.py (DLA de Witten et Sander) avec en plus :
#  1) des OBSTACLES : des cases où les particules ne peuvent pas aller et où elles ne collent pas
#     (comme des grains de sable inertes dans un milieu poreux, ou les parois d'une cellule)
#  2) le COURANT de code_courant.py (on peut combiner obstacles + courant)
#  3) une PROBABILITÉ DE COLLAGE s < 1 (section II.C de l'article, figures 5 et 6)
#     et le "modèle t" de l'article : s = t^(3-B) avec B = nombre de voisins occupés (équation 16, figures 7 et 8)
#c'est ce fichier que les autres codes (analyse_dla.py, ...) importent : avec obstacles=None, courant=0 et
#proba_collage=1 on retrouve exactement la DLA de premier_code.py
#
#règle pour les obstacles : si la particule tire un pas qui l'envoie dans un obstacle, le pas est REFUSÉ et elle
#reste sur place pendant ce pas. c'est une paroi "réfléchissante".
#pourquoi rester sur place et pas retirer une autre direction : avec cette règle la marche reste symétrique
#(la proba d'aller de a vers b est la même que de b vers a), donc sans agrégat la densité de particules reste
#uniforme dans l'espace libre, c'est bien ce qu'on attend d'une paroi qui ne fait que bloquer
#
#problème potentiel important : l'injection. sans obstacles, injecter uniformément sur un cercle qui entoure
#l'agrégat est EXACT (propriété de la moyenne des fonctions harmoniques : partir uniformément d'un cercle revient
#au même que venir de l'infini). mais ça ne marche que si le cercle entoure TOUT ce qui perturbe la diffusion,
#donc aussi les obstacles. si on injectait à rmax + 5 alors que l'agrégat est enfermé dans une cage, les particules
#apparaîtraient DANS la cage, ce qui n'a pas de sens physique. donc ici : r_spawn = max(rmax + 5, R_obstacles + 3)

#déplacements autorisés : haut, bas, gauche, droite (pas de diagonale)
DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

#on garde toujours une bande vide de cette largeur le long des bords de la grille (voir distance_aux_obstacles)
MARGE_BORD = 5


#############################################################################
#  PETITES FONCTIONS DE BASE
#############################################################################

def distance_au_centre(x, y, grid_center):
    #distance euclidienne entre le site (x, y) et la graine au centre
    dx = x - grid_center
    dy = y - grid_center
    return math.sqrt(dx * dx + dy * dy)


def est_dans_la_grille(x, y, grid_size):
    #on vérifie que la particule est dans les limites de la grille
    if x < 0 or x >= grid_size:
        return False
    if y < 0 or y >= grid_size:
        return False
    return True


def nombre_voisins_occupes(grid, x, y):
    #B dans l'article : nombre de voisins (parmi les 4) qui font partie de l'agrégat
    B = 0
    for dx, dy in DIRECTIONS:
        if grid[x + dx, y + dy] == 1:
            B = B + 1
    return B


def probabilite_de_collage(B, proba_collage, parametre_t):
    #B = 0 : aucun voisin dans l'agrégat, la particule ne peut pas coller
    if B == 0:
        return 0.0
    #modèle t de l'article (équation 16) : s = t^(3-B) sur le réseau carré
    #B = 1 (une pointe) : s = t² ; B = 2 : s = t ; B = 3 ou 4 (un trou) : s = 1
    #ça favorise le remplissage des creux => branches plus épaisses à petite échelle
    if parametre_t is not None:
        s = parametre_t ** (3 - B)
        return min(s, 1.0)
    #sinon probabilité de collage constante s (s = 1 : DLA normale de Witten et Sander)
    return proba_collage


def probabilites_des_pas(courant, angle_courant):
    #même chose que dans code_courant.py : p(direction d) = (1 + courant * (d . u)) / 4
    if courant < 0 or courant > 1:
        raise ValueError("le courant doit être entre 0 et 1 sinon certaines probabilités deviennent négatives")
    angle = math.radians(angle_courant)
    ux = math.cos(angle)
    uy = math.sin(angle)
    probas_cumulees = []
    total = 0.0
    for dx, dy in DIRECTIONS:
        p = (1 + courant * (dx * ux + dy * uy)) / 4
        total = total + p
        probas_cumulees.append(total)
    #à cause des arrondis le dernier peut valoir 0.9999999999, on force 1
    probas_cumulees[-1] = 1.0
    return probas_cumulees


def tirer_direction(probas_cumulees):
    #on tire un nombre entre 0 et 1 et on regarde dans quel intervalle il tombe
    tirage = random.random()
    numero = 0
    while tirage > probas_cumulees[numero]:
        numero = numero + 1
    return DIRECTIONS[numero]


def position_injection(grid_center, r_spawn):
    #on tire un angle aléatoire pour la particule, toutes les particules spawn au même rayon r_spawn
    #(r_spawn est au delà de tous les obstacles donc on ne peut pas tomber dans un obstacle)
    theta = random.uniform(0, 2 * math.pi)
    x = int(round(grid_center + r_spawn * math.cos(theta)))
    y = int(round(grid_center + r_spawn * math.sin(theta)))
    return x, y


#############################################################################
#  DISTANCE AUX OBSTACLES (pour savoir jusqu'où on peut sauter)
#############################################################################

def carte_des_distances(obstacles):
    #pour chaque case libre on calcule UNE FOIS la distance à l'obstacle le plus proche
    #(les obstacles ne bougent pas donc ça ne change jamais)
    #distance_transform_edt de scipy fait exactement ça : pour chaque case non nulle, la distance euclidienne
    #à la case nulle la plus proche. on lui donne "pas obstacle" pour que les obstacles soient les cases nulles
    if obstacles is None or not obstacles.any():
        return None
    return distance_transform_edt(~obstacles)


def distance_aux_obstacles(x, y, carte, grid_size):
    #pas d'obstacles du tout : distance infinie
    if carte is None:
        return math.inf
    #dans la grille : on lit la carte
    if est_dans_la_grille(x, y, grid_size):
        return carte[x, y]
    #hors de la grille : il n'y a pas d'obstacle dehors, et dedans ils sont tous à au moins MARGE_BORD du bord
    #donc la distance à un obstacle est au moins la distance au carré [MARGE_BORD, grid_size - 1 - MARGE_BORD]²
    bas = MARGE_BORD
    haut = grid_size - 1 - MARGE_BORD
    ecart_x = max(bas - x, 0, x - haut)
    ecart_y = max(bas - y, 0, y - haut)
    return math.sqrt(ecart_x * ecart_x + ecart_y * ecart_y)


def saut_rapide(x, y, longueur, courant, angle_courant):
    #astuce de Meakin (voir premier_code.py) + loi de von Mises pour le courant (voir code_courant.py)
    #avec courant = 0 la loi de von Mises est la loi uniforme
    #ce saut n'est valable que si AUCUN obstacle et AUCUN site de l'agrégat n'est dans le disque de rayon "longueur"
    #(sinon la vraie marche aurait pu être bloquée ou collée avant de sortir du disque)
    kappa = courant * longueur
    theta = random.vonmisesvariate(math.radians(angle_courant), kappa)
    x_new = int(round(x + longueur * math.cos(theta)))
    y_new = int(round(y + longueur * math.sin(theta)))
    return x_new, y_new


#############################################################################
#  UNE PARTICULE
#############################################################################

def lancer_une_particule(grid, obstacles, carte, grid_center, rmax, r_spawn, r_kill, probas_cumulees,
                         courant, angle_courant, proba_collage, parametre_t, utiliser_sauts):
    #on fait marcher UNE particule jusqu'à ce qu'elle colle (on renvoie sa position)
    #ou qu'elle soit détruite (on renvoie None)
    #ATTENTION cette fonction NE MODIFIE PAS la grille, c'est simulator qui ajoute la particule
    #(ça permet de l'utiliser aussi pour "sonder" où les particules arriveraient, voir analyse_dla.py)
    grid_size = grid.shape[0]
    x, y = position_injection(grid_center, r_spawn)

    while True:
        d = distance_au_centre(x, y, grid_center)

        #si la particule touche le cercle de destruction, on l'élimine
        if d > r_kill:
            return None

        #longueur du saut possible : il faut rester loin de l'agrégat ET des obstacles
        #tous les sites occupés sont à une distance <= rmax du centre, donc à une distance >= d - rmax de la particule
        #on garde une marge de 2 mailles pour l'arrondi sur le réseau
        longueur_agregat = d - rmax - 2
        longueur_obstacles = distance_aux_obstacles(x, y, carte, grid_size) - 2
        longueur = min(longueur_agregat, longueur_obstacles)
        if utiliser_sauts and longueur >= 2:
            x, y = saut_rapide(x, y, longueur, courant, angle_courant)
            continue

        #sinon : marche aléatoire normale sur le réseau
        #sécurité : on doit avoir les 4 voisins dans la grille. ça ne devrait pas arriver grâce à MARGE_BORD
        #et à la condition d'arrêt de simulator, sauf si utiliser_sauts = False avec un r_kill trop grand
        if x < 1 or y < 1 or x > grid_size - 2 or y > grid_size - 2:
            return None

        #contact avec l'agrégat : la particule colle avec la probabilité s
        B = nombre_voisins_occupes(grid, x, y)
        if B > 0:
            s = probabilite_de_collage(B, proba_collage, parametre_t)
            if random.random() < s:
                return x, y

        #on tire le pas (biaisé par le courant)
        dx, dy = tirer_direction(probas_cumulees)
        x_new = x + dx
        y_new = y + dy
        #pas refusé si on rentre dans un obstacle ou dans l'agrégat (possible seulement si s < 1)
        if obstacles is not None and obstacles[x_new, y_new]:
            continue
        if grid[x_new, y_new] == 1:
            continue
        #on met à jour les coordonnées de la particule
        x, y = x_new, y_new


#############################################################################
#  SIMULATION COMPLÈTE
#############################################################################

def rayon_des_obstacles(obstacles, grid_center):
    #distance au centre de l'obstacle le plus éloigné (0 s'il n'y a pas d'obstacle)
    if obstacles is None or not obstacles.any():
        return 0.0
    xs, ys = np.nonzero(obstacles)
    distances = np.sqrt((xs - grid_center) ** 2 + (ys - grid_center) ** 2)
    return float(distances.max())


def simulator(grid_size, n_particles, obstacles=None, courant=0.0, angle_courant=0.0,
              proba_collage=1.0, parametre_t=None, utiliser_sauts=True, graine=None, bavard=True):
    #obstacles : tableau de booléens de taille (grid_size, grid_size), True = obstacle (ou None)
    #courant, angle_courant : comme dans code_courant.py
    #proba_collage : s de l'article (1 = DLA normale)
    #parametre_t : si on le donne, on utilise le modèle s = t^(3-B) à la place de proba_collage
    #n_particles = nombre de particules COLLÉES qu'on veut
    if graine is not None:
        random.seed(graine)
        np.random.seed(graine)

    grid = np.zeros((grid_size, grid_size), dtype=np.int8)
    grid_center = grid_size // 2
    if obstacles is not None:
        obstacles = obstacles.astype(bool)
        if obstacles[grid_center, grid_center]:
            raise ValueError("la graine au centre est dans un obstacle")
    #on place une particule au centre de la grille
    grid[grid_center, grid_center] = 1

    carte = carte_des_distances(obstacles)
    R_obstacles = rayon_des_obstacles(obstacles, grid_center)
    probas_cumulees = probabilites_des_pas(courant, angle_courant)

    positions = [(grid_center, grid_center)]
    radii = []
    rmax = 1.0
    n_lancees = 0

    while len(radii) < n_particles:
        #cercle d'injection : au delà de l'agrégat ET des obstacles (voir le commentaire en haut du fichier)
        r_spawn = max(rmax + 5.0, R_obstacles + 3.0)
        #cercle de destruction (voir premier_code.py)
        if utiliser_sauts:
            r_kill = 20.0 * r_spawn
        else:
            r_kill = min(3.0 * r_spawn, grid_center - 2)

        #on arrête si l'agrégat arrive près du bord de la grille
        if r_spawn + 3 >= grid_center - MARGE_BORD:
            if bavard:
                print(f"arrêt : l'agrégat (ou les obstacles) touche presque le bord de la grille ({len(radii)} particules collées)")
            break

        n_lancees += 1
        resultat = lancer_une_particule(grid, obstacles, carte, grid_center, rmax, r_spawn, r_kill, probas_cumulees,
                                        courant, angle_courant, proba_collage, parametre_t, utiliser_sauts)

        #particule détruite : on en relance une autre
        if resultat is None:
            continue

        x, y = resultat
        grid[x, y] = 1
        positions.append((x, y))
        r = distance_au_centre(x, y, grid_center)
        radii.append(r)
        rmax = max(rmax, r)

    if bavard:
        print(f"{len(radii)} particules collées pour {n_lancees} lancées")
    return grid, np.array(radii), np.array(positions)


#############################################################################
#  FABRIQUER DES OBSTACLES
#############################################################################

def grille_vide(grid_size):
    return np.zeros((grid_size, grid_size), dtype=bool)


def nettoyer(obstacles, rayon_libre_centre=2):
    #on enlève les obstacles près des bords (voir distance_aux_obstacles) et autour de la graine
    obstacles[:MARGE_BORD, :] = False
    obstacles[-MARGE_BORD:, :] = False
    obstacles[:, :MARGE_BORD] = False
    obstacles[:, -MARGE_BORD:] = False
    grid_size = obstacles.shape[0]
    c = grid_size // 2
    x, y = np.indices(obstacles.shape)
    autour_graine = (x - c) ** 2 + (y - c) ** 2 <= rayon_libre_centre ** 2
    obstacles[autour_graine] = False
    return obstacles


def obstacle_disque(grid_size, x_centre, y_centre, rayon):
    #un disque plein (un "rocher") centré en (x_centre, y_centre) en coordonnées de la grille
    obstacles = grille_vide(grid_size)
    x, y = np.indices(obstacles.shape)
    obstacles[(x - x_centre) ** 2 + (y - y_centre) ** 2 <= rayon ** 2] = True
    return nettoyer(obstacles)


def obstacle_mur_avec_fente(grid_size, x_mur, demi_longueur, largeur_fente, epaisseur=2):
    #un mur vertical (x = x_mur) de longueur 2 * demi_longueur centré sur la graine, avec une fente au milieu
    obstacles = grille_vide(grid_size)
    c = grid_size // 2
    for x in range(x_mur, x_mur + epaisseur):
        for y in range(c - demi_longueur, c + demi_longueur + 1):
            dans_la_fente = abs(y - c) <= largeur_fente // 2
            if not dans_la_fente:
                obstacles[x, y] = True
    return nettoyer(obstacles)


def obstacle_cage(grid_size, demi_cote, largeur_ouverture, epaisseur=2):
    #une boîte carrée autour de la graine, avec une seule ouverture sur le côté droit (x positif)
    #les particules ne peuvent entrer que par l'ouverture : l'agrégat va pousser vers elle
    obstacles = grille_vide(grid_size)
    c = grid_size // 2
    x, y = np.indices(obstacles.shape)
    dans_le_grand_carre = (abs(x - c) <= demi_cote + epaisseur) & (abs(y - c) <= demi_cote + epaisseur)
    dans_le_petit_carre = (abs(x - c) <= demi_cote) & (abs(y - c) <= demi_cote)
    obstacles[dans_le_grand_carre & ~dans_le_petit_carre] = True
    #on perce l'ouverture sur le côté droit
    ouverture = (x > c + demi_cote) & (abs(y - c) <= largeur_ouverture // 2)
    obstacles[ouverture] = False
    return nettoyer(obstacles)


def obstacles_aleatoires(grid_size, densite, rayon_max, rayon_libre_centre=3, graine=None):
    #milieu poreux : chaque case à moins de rayon_max du centre est un obstacle avec la probabilité "densite"
    #problème potentiel : au delà de densite ~ 0.41 les cases LIBRES ne percolent plus (seuil de percolation
    #de sites sur le réseau carré : p_c = 0.5927 pour les cases libres, donc 1 - 0.5927 = 0.407 pour les obstacles)
    #la graine se retrouve alors enfermée dans un petit îlot libre et l'agrégat ne peut plus grandir
    #(les particules ne peuvent plus l'atteindre depuis l'extérieur) => la simulation tourne à vide
    #on limite les obstacles à un disque de rayon rayon_max : au delà, l'espace est libre et les sauts marchent
    generateur = np.random.default_rng(graine)
    obstacles = generateur.random((grid_size, grid_size)) < densite
    c = grid_size // 2
    x, y = np.indices(obstacles.shape)
    obstacles[(x - c) ** 2 + (y - c) ** 2 > rayon_max ** 2] = False
    return nettoyer(obstacles, rayon_libre_centre)


#############################################################################
#  DIMENSION FRACTALE (mêmes fonctions que dans premier_code.py)
#############################################################################

def dimension_rayon_giration(positions, n_min=50):
    #n ~ Rg^D pendant la croissance (voir premier_code.py)
    x = positions[:, 0].astype(float)
    y = positions[:, 1].astype(float)
    n = np.arange(1, len(x) + 1)
    rg = np.sqrt(np.cumsum(x * x) / n - (np.cumsum(x) / n) ** 2 + np.cumsum(y * y) / n - (np.cumsum(y) / n) ** 2)
    garder = n >= n_min
    coeffs = np.polyfit(np.log(rg[garder]), np.log(n[garder]), 1)
    return coeffs[0]


#############################################################################
#  FIGURES
#############################################################################

def dessiner(ax, grid, positions, obstacles, titre):
    #obstacles en gris, agrégat coloré par ordre d'arrivée
    #on transpose et on met origin='lower' pour que x soit horizontal et y vertical
    if obstacles is not None:
        fond = np.where(obstacles, 0.6, 1.0)
        ax.imshow(fond.T, origin='lower', cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ordre = np.full(grid.shape, np.nan)
    for i, (x, y) in enumerate(positions):
        ordre[x, y] = i
    ax.imshow(ordre.T, origin='lower', cmap='viridis', interpolation='nearest')
    ax.set_title(titre)


def etude_milieu_poreux(densites=(0.0, 0.1, 0.2, 0.3, 0.35, 0.38), n_particles=1500, n_tirages=3, grid_size=241):
    #comment la dimension change quand on ajoute de plus en plus d'obstacles au hasard
    #on s'attend à deux effets qui se contrarient :
    #  - les obstacles bloquent certaines directions : les branches doivent contourner, l'agrégat suit les
    #    "chemins" libres du milieu, qui sont eux-mêmes tortueux
    #  - près du seuil de percolation (densité ~ 0.41) l'espace libre devient lui-même un fractal mince et
    #    l'agrégat ne peut pas être plus "épais" que l'espace qui lui est offert
    #problème potentiel : rayon_max = 70 et 1500 particules donnent un agrégat de rayon ~ 50-70, donc on mesure
    #D sur à peine plus d'une décade de tailles, avec de grosses fluctuations d'un tirage à l'autre
    print("\n===== milieu poreux : D en fonction de la densité d'obstacles =====")
    moyennes = []
    erreurs = []
    for densite in densites:
        valeurs = []
        for tirage in range(n_tirages):
            obstacles = obstacles_aleatoires(grid_size, densite, 70, graine=100 * tirage + 7)
            grid, radii, positions = simulator(grid_size, n_particles, obstacles=obstacles, graine=tirage, bavard=False)
            valeurs.append(dimension_rayon_giration(positions))
        moyennes.append(np.mean(valeurs))
        erreurs.append(np.std(valeurs, ddof=1) / math.sqrt(n_tirages))
        print(f"densité d'obstacles {densite:.2f} : D = {moyennes[-1]:.2f} +- {erreurs[-1]:.2f}")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(densites, moyennes, yerr=erreurs, fmt='o-')
    ax.axvline(1 - 0.5927, color='gray', ls='--', label='seuil de percolation des cases libres')
    ax.set_xlabel('densité d\'obstacles')
    ax.set_ylabel('D (rayon de giration)')
    ax.set_title('DLA dans un milieu poreux')
    ax.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure("obstacles_poreux_dimension.png"), dpi=120)
    plt.close()


def chemin_figure(nom):
    import os
    os.makedirs("figures", exist_ok=True)
    return os.path.join("figures", nom)


if __name__ == "__main__":
    grid_size = 241
    c = grid_size // 2
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    #1) un rocher à droite de la graine : effet d'OMBRE, les particules qui viennent de la droite sont bloquées
    obstacles = obstacle_disque(grid_size, c + 35, c, 12)
    grid, radii, positions = simulator(grid_size, 3000, obstacles=obstacles, graine=1)
    dessiner(axes[0, 0], grid, positions, obstacles, 'rocher (ombre)')

    #2) la graine enfermée dans une cage ouverte à droite
    obstacles = obstacle_cage(grid_size, 25, 6)
    grid, radii, positions = simulator(grid_size, 3000, obstacles=obstacles, graine=2)
    dessiner(axes[0, 1], grid, positions, obstacles, 'cage avec une ouverture')

    #3) un mur avec une fente + un courant qui pousse les particules vers la gauche, à travers la fente
    obstacles = obstacle_mur_avec_fente(grid_size, c + 20, 60, 7)
    grid, radii, positions = simulator(grid_size, 3000, obstacles=obstacles, courant=0.1, angle_courant=180, graine=3)
    dessiner(axes[1, 0], grid, positions, obstacles, 'mur avec fente + courant vers la gauche')

    #4) milieu poreux : 25% des cases sont des obstacles dans un disque de rayon 70
    obstacles = obstacles_aleatoires(grid_size, 0.25, 70, graine=4)
    grid, radii, positions = simulator(grid_size, 2000, obstacles=obstacles, graine=4)
    print(f"milieu poreux 25% : D (rayon de giration) = {dimension_rayon_giration(positions):.2f}")
    dessiner(axes[1, 1], grid, positions, obstacles, 'milieu poreux (25% d\'obstacles)')

    plt.tight_layout()
    plt.savefig(chemin_figure("obstacles.png"), dpi=120)
    plt.show()

    etude_milieu_poreux()
