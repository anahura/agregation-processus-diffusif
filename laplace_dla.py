import os
import numpy as np
import random
import math
import matplotlib.pyplot as plt

from code_obstacles import simulator, dimension_rayon_giration
from analyse_dla import mesure_harmonique, recadrer

#ce fichier teste l'ANALOGIE ÉLECTROSTATIQUE de la section II.A de l'article :
#
#u(x, k) = probabilité qu'un marcheur soit sur le site x au pas k. une marche aléatoire vérifie (équation 2a)
#     u(x, k+1) = (1/4) somme sur les 4 voisins de u(x + l, k)
#c'est la version discrète de l'équation de diffusion du/dt = eta laplacien(u) (2b)
#les sites du périmètre absorbent les marcheurs donc u = 0 sur ces sites
#la probabilité qu'un site du périmètre gagne une particule est le flux qui y entre (équation 3a)
#     v(x) = (1/4) somme sur les voisins de u(x + l)
#l'agrégat grandit très lentement par rapport au temps que mettent les marcheurs à diffuser, donc on peut oublier
#du/dt (approximation "adiabatique" de la section III) : u vérifie l'équation de LAPLACE, laplacien(u) = 0,
#avec u = 0 sur le périmètre et u = 1 très loin. c'est exactement le potentiel électrique autour d'un conducteur
#à la masse, et la vitesse de croissance est le champ électrique à la surface (3b). les pointes ont un champ
#plus fort (effet de pointe) donc elles poussent plus vite : c'est l'origine de l'instabilité
#
#partie 1 : on vérifie que v(x) calculé par Laplace = probabilité d'arrivée mesurée avec des marcheurs
#partie 2 : on généralise (modèle de Niemeyer, Pietronero et Wiesmann 1984, "dielectric breakdown model") :
#           proba de croissance proportionnelle à u^eta.  eta = 0 : tous les sites du périmètre sont
#           équivalents, c'est le modèle d'EDEN (les "growing animals" de l'article), eta = 1 : DLA,
#           eta > 1 : les pointes sont encore plus favorisées

DOSSIER_FIGURES = "figures"


def chemin_figure(nom):
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    return os.path.join(DOSSIER_FIGURES, nom)


#############################################################################
#  RÉSOLUTION DE L'ÉQUATION DE LAPLACE PAR RELAXATION
#############################################################################

def damier(forme):
    #cases "noires" (x + y pair) et "rouges" (x + y impair) : les 4 voisins d'une case noire sont rouges
    x, y = np.indices(forme)
    noires = (x + y) % 2 == 0
    return noires, ~noires


def moyenne_des_voisins(u):
    #(u(x+1,y) + u(x-1,y) + u(x,y+1) + u(x,y-1)) / 4 pour toutes les cases d'un coup
    #np.roll fait "tourner" le tableau, donc le bord droit est voisin du bord gauche : ça ne pose pas de problème
    #ici car les bords du tableau sont toujours des cases FIXÉES (u = 1 hors du cercle extérieur)
    return 0.25 * (np.roll(u, 1, axis=0) + np.roll(u, -1, axis=0) + np.roll(u, 1, axis=1) + np.roll(u, -1, axis=1))


def omega_optimal(taille):
    #sur-relaxation (SOR) : au lieu de remplacer u par la moyenne des voisins, on va un peu "plus loin"
    #   u_nouveau = u + omega * (moyenne - u)   avec 1 < omega < 2
    #pour un carré de N cases de côté, le meilleur omega est 2 / (1 + sin(pi / N)) (résultat classique)
    #avec omega = 1 (méthode de Gauss-Seidel) il faudrait ~ N² itérations, avec omega optimal ~ N
    return 2 / (1 + math.sin(math.pi / taille))


def resoudre_laplace(u, inconnues, tolerance=1e-10, n_max=20000, omega=None):
    #u : tableau de départ, déjà rempli avec les bonnes valeurs sur les cases fixées
    #inconnues : tableau de booléens, True là où u n'est pas fixé (jamais sur le bord du tableau)
    #on répète : chaque case inconnue prend (presque) la moyenne de ses voisins, jusqu'à ce que plus rien ne bouge
    #problème potentiel : le critère "la plus grande variation est < tolerance" sous-estime l'erreur réelle
    #(la convergence est lente donc l'erreur restante est ~ variation / (1 - facteur de convergence) ~ 50x plus
    #grande). on prend donc une tolérance très petite
    if omega is None:
        omega = omega_optimal(u.shape[0])
    noires, rouges = damier(u.shape)
    #on travaille sur l'intérieur du tableau (sans la première et la dernière ligne/colonne) :
    #u[1:-1, 1:-1] sont les cases, u[2:, 1:-1] leurs voisins du dessous, etc. c'est beaucoup plus rapide que
    #np.roll (pas de copie du tableau) et ça évite le problème du bord qui "fait le tour"
    masques = [(inconnues & noires)[1:-1, 1:-1], (inconnues & rouges)[1:-1, 1:-1]]
    centre = u[1:-1, 1:-1]
    for iteration in range(n_max):
        plus_grande_variation = 0.0
        #on met à jour les noires puis les rouges : les rouges utilisent déjà les nouvelles valeurs des noires
        for masque in masques:
            moyenne = 0.25 * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2])
            variation = np.where(masque, omega * (moyenne - centre), 0.0)
            #centre est une "vue" sur u : modifier centre modifie u directement
            centre += variation
            plus_grande_variation = max(plus_grande_variation, np.abs(variation).max())
        if plus_grande_variation < tolerance:
            return u, iteration + 1
    print(f"attention : la relaxation n'a pas convergé en {n_max} itérations (variation {plus_grande_variation:.1e})")
    return u, n_max


def sites_du_perimetre(grid, interdits=None):
    #cases vides qui ont au moins un voisin dans l'agrégat
    occupe = grid == 1
    voisin_occupe = (np.roll(occupe, 1, axis=0) | np.roll(occupe, -1, axis=0) |
                     np.roll(occupe, 1, axis=1) | np.roll(occupe, -1, axis=1))
    perimetre = voisin_occupe & ~occupe
    if interdits is not None:
        perimetre = perimetre & ~interdits
    return perimetre


def disque(forme, rayon):
    c = forme[0] // 2
    x, y = np.indices(forme)
    return (x - c) ** 2 + (y - c) ** 2 <= rayon ** 2


#############################################################################
#  PARTIE 1 : MARCHEURS CONTRE LAPLACE
#############################################################################

def probabilites_laplace_marcheurs(grid, R_ext):
    #exactement la règle des marcheurs de Witten et Sander : ils s'arrêtent sur un site du PÉRIMÈTRE, donc les
    #sites absorbants (u = 0) sont l'agrégat ET son périmètre, et la proba de croissance du site x du périmètre est
    #v(x) = (1/4) somme sur ses voisins de u   (équation 3a)
    #ATTENTION c'est un point où on se trompe facilement : si on mettait u = 0 seulement sur l'agrégat (comme on
    #fait d'habitude en électrostatique) on décrirait des marcheurs qui collent en ENTRANT dans l'agrégat,
    #ce qui est la règle de l'ancien premier_code.py, pas celle de l'article. les deux donnent la même dimension
    #mais pas exactement les mêmes probabilités site par site
    perimetre = sites_du_perimetre(grid)
    absorbant = (grid == 1) | perimetre
    interieur = disque(grid.shape, R_ext)
    u = np.ones(grid.shape)
    u[absorbant] = 0.0
    inconnues = interieur & ~absorbant
    #tolérance très petite : les sites les plus écrantés ont des probabilités < 1e-10 (voir l'histogramme)
    u, n_iterations = resoudre_laplace(u, inconnues, tolerance=1e-13, n_max=100000)
    print(f"relaxation : {n_iterations} itérations")
    v = moyenne_des_voisins(u)
    v[~perimetre] = 0.0
    return v / v.sum(), u


def comparer_laplace_marcheurs(n_particles=2000, n_sondes=100000, grid_size=301):
    print("\n===== partie 1 : marcheurs contre Laplace =====")
    grid, radii, positions = simulator(grid_size, n_particles, graine=31, bavard=False)
    rmax = radii.max()
    #cercle extérieur où u = 1 : le plus loin possible dans la grille (les marcheurs viennent de l'infini)
    #problème potentiel : en 2D le potentiel varie comme log(r) donc il faudrait R_ext infini. en pratique quand
    #R_ext >> rmax le cercle extérieur ne change presque plus la RÉPARTITION du flux sur l'agrégat (on normalise)
    R_ext = grid_size // 2 - 2
    print(f"rmax = {rmax:.0f}, cercle extérieur R_ext = {R_ext} ({R_ext / rmax:.1f} rmax)")
    p_laplace, u = probabilites_laplace_marcheurs(grid, R_ext)
    p_marcheurs = mesure_harmonique(grid, n_sondes, graine=1)

    perimetre = p_laplace > 0
    a = p_laplace[perimetre]
    b = p_marcheurs[perimetre]
    #on compare seulement les sites assez touchés pour que le comptage soit précis (erreur relative ~ 1/racine(n))
    assez = b * n_sondes >= 20
    ecart_relatif = (b[assez] - a[assez]) / a[assez]
    print(f"{assez.sum()} sites touchés au moins 20 fois : écart relatif moyen {np.mean(ecart_relatif):+.3f},"
          f" écart-type {np.std(ecart_relatif):.3f}, attendu par le seul bruit de comptage ~"
          f" {np.mean(1 / np.sqrt(b[assez] * n_sondes)):.3f}")
    print(f"probabilité de croissance la plus grande (Laplace) : {a.max():.1e},"
          f" {np.sum(a < 1e-9)} sites sur {len(a)} ont une probabilité < 1e-9")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    ax = axes[0]
    ax.loglog(a, np.maximum(b, 0.3 / n_sondes), '.', ms=3, alpha=0.5)
    ligne = np.logspace(np.log10(a.min()), np.log10(a.max()), 10)
    ax.loglog(ligne, ligne, 'r-', label='y = x')
    ax.axhline(1 / n_sondes, color='gray', ls='--', label='1 / nombre de sondes')
    ax.set_xlabel('probabilité de croissance (Laplace)')
    ax.set_ylabel('probabilité de croissance (marcheurs)')
    ax.set_title('les deux méthodes donnent la même chose')
    ax.legend()
    ax = axes[1]
    image = np.where(grid == 1, np.nan, u)
    im = ax.imshow(image.T, origin='lower', cmap='viridis')
    plt.colorbar(im, ax=ax, label='u (densité de marcheurs)')
    ax.contour(u.T, levels=[0.1, 0.2, 0.3, 0.4], colors='white', linewidths=0.6)
    centre = grid_size // 2
    ax.set_xlim(centre - 1.3 * rmax, centre + 1.3 * rmax)
    ax.set_ylim(centre - 1.3 * rmax, centre + 1.3 * rmax)
    ax.set_title('potentiel u autour de l\'agrégat')
    ax = axes[2]
    #ATTENTION artefact rencontré : avec une tolérance de 1e-10 l'histogramme avait un pic vers 1e-11, et avec
    #1e-13 le pic passait vers 1e-14 (et il y avait même des valeurs légèrement négatives). ces valeurs-là ne
    #sont pas de la physique, c'est la précision de la relaxation. on ne trace que ce qui est au dessus de 1e-11
    #(le nombre de sites sous 1e-9 ne change pas avec la tolérance, ces sites sont bien très écrantés)
    fiables = a > 1e-11
    print(f"{np.sum(~fiables)} sites ont une probabilité < 1e-11 (en dessous de la précision du calcul)")
    ax.hist(np.log10(a[fiables]), bins=50)
    ax.set_xlabel('log10(probabilité de croissance)')
    ax.set_ylabel('nombre de sites du périmètre')
    ax.set_title('les probabilités couvrent beaucoup de décades')
    plt.tight_layout()
    plt.savefig(chemin_figure("laplace_contre_marcheurs.png"), dpi=120)
    plt.close()


#############################################################################
#  PARTIE 2 : MODÈLE ETA (DIELECTRIC BREAKDOWN MODEL)
#############################################################################

def choisir_un_site(probabilites):
    #tirage d'un site avec des probabilités données (méthode des probabilités cumulées)
    cumul = np.cumsum(probabilites)
    tirage = random.random() * cumul[-1]
    return int(np.searchsorted(cumul, tirage))


def croissance_eta(eta, grid_size, n_max, graine=None):
    #ici on prend la convention habituelle du modèle de Niemeyer et al. : u = 0 sur l'agrégat, u = 1 sur le cercle
    #extérieur, et le site x du périmètre pousse avec une proba proportionnelle à u(x)^eta
    #pour eta = 0 on n'a même pas besoin de résoudre Laplace : c'est le modèle d'Eden
    if graine is not None:
        random.seed(graine)
    c = grid_size // 2
    R_ext = c - 2
    grid = np.zeros((grid_size, grid_size), dtype=np.int8)
    grid[c, c] = 1
    interieur = disque(grid.shape, R_ext)
    #on part de u = 1 partout : on réutilise u d'une étape à l'autre ("démarrage à chaud") car ajouter une
    #particule ne change u qu'un peu, la relaxation converge alors en quelques dizaines d'itérations
    u = np.ones(grid.shape)
    u[c, c] = 0.0
    positions = [(c, c)]
    rmax = 0.0
    omega = omega_optimal(grid_size)
    while len(positions) < n_max:
        perimetre = sites_du_perimetre(grid)
        xs, ys = np.nonzero(perimetre)
        if eta == 0:
            probabilites = np.ones(len(xs))
        else:
            inconnues = interieur & (grid == 0)
            #problème potentiel : tolérance moins stricte qu'en partie 1 pour que ce soit assez rapide.
            #les sites très écrantés (u < 1e-5) ont alors une valeur imprécise, mais ils ne poussent presque jamais
            u, n_it = resoudre_laplace(u, inconnues, tolerance=1e-6, omega=omega)
            probabilites = np.maximum(u[xs, ys], 0.0) ** eta
        numero = choisir_un_site(probabilites)
        x, y = xs[numero], ys[numero]
        grid[x, y] = 1
        u[x, y] = 0.0
        positions.append((x, y))
        rmax = max(rmax, math.sqrt((x - c) ** 2 + (y - c) ** 2))
        #on s'arrête quand l'agrégat atteint la moitié du cercle extérieur (sinon le cercle extérieur, qui
        #devrait être à l'infini, déforme la croissance)
        if rmax > R_ext / 2:
            break
    return grid, np.array(positions)


def modele_eta(valeurs_eta=(0, 0.5, 1, 2, 4), grid_size=151):
    print("\n===== partie 2 : modèle eta (Eden -> DLA -> plus filamenteux) =====")
    fig, axes = plt.subplots(1, len(valeurs_eta), figsize=(4 * len(valeurs_eta), 4.5))
    for numero, eta in enumerate(valeurs_eta):
        grid, positions = croissance_eta(eta, grid_size, n_max=6000, graine=eta_vers_graine(eta))
        D = dimension_rayon_giration(positions, n_min=30)
        D_masse = dimension_masse_rayon(positions, grid_size // 2)
        print(f"eta = {eta} : {len(positions)} particules, D (rayon de giration) = {D:.2f},"
              f" D (masse-rayon) = {D_masse:.2f}")
        ax = axes[numero]
        ax.imshow(recadrer(grid).T, origin='lower', cmap='binary', interpolation='nearest')
        nom = {0: ' (Eden)', 1: ' (DLA)'}.get(eta, '')
        ax.set_title(f'eta = {eta}{nom}\nD masse-rayon = {D_masse:.2f}, D giration = {D:.2f}')
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(chemin_figure("modele_eta.png"), dpi=120)
    plt.close()


def dimension_masse_rayon(positions, c):
    #N(r) ~ r^D en comptant les particules à moins de r de la graine (voir premier_code.py)
    #pourquoi on rajoute cette méthode ici : pour Eden (eta = 0) le rayon de giration donne D ~ 2.2 > 2, ce qui
    #est impossible pour un objet dans le plan. la raison : dans le modèle d'Eden les trous à l'intérieur
    #continuent à se boucher pendant la croissance, donc la densité augmente avec le temps et n grandit plus vite
    #que Rg² : c'est un effet transitoire de taille finie. la méthode masse-rayon, qui regarde l'agrégat final,
    #n'a pas ce problème
    distances = np.sqrt(((positions - c) ** 2).sum(axis=1))
    rmax = distances.max()
    rayons = np.logspace(np.log10(2), np.log10(rmax / 2), 12)
    N = np.array([np.sum(distances <= r) for r in rayons])
    coeffs = np.polyfit(np.log(rayons), np.log(N), 1)
    return coeffs[0]


def eta_vers_graine(eta):
    return int(10 * eta) + 1


if __name__ == "__main__":
    comparer_laplace_marcheurs()
    modele_eta()
