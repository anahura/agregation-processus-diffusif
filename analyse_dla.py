import os
import numpy as np
import random
import math
import matplotlib.pyplot as plt

#on réutilise le moteur de simulation de code_obstacles.py (sans obstacles et sans courant c'est la DLA normale)
from code_obstacles import simulator, lancer_une_particule, probabilites_des_pas, dimension_rayon_giration

#ce fichier refait les MESURES de l'article de Witten et Sander (1983) :
#  partie 1 : la fonction de corrélation densité-densité c(r) ~ r^(-A) et D = d - A   (équations 1, 8, 9, figure 3, table I)
#  partie 2 : l'universalité quand la probabilité de collage s < 1 (équations 11-16, figures 5 à 8)
#  partie 3 : le facteur de structure S(q) ~ q^(-D) (ce qu'on mesurerait par diffusion de rayons X, équation 32)
#  partie 4 : l'écrantage (figure 1b) : où arrivent les particules sur un agrégat déjà formé
#toutes les figures sont enregistrées dans le dossier figures/

DOSSIER_FIGURES = "figures"


def chemin_figure(nom):
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    return os.path.join(DOSSIER_FIGURES, nom)


#############################################################################
#  PARTIE 1 : FONCTION DE CORRÉLATION c(r)
#############################################################################

def recadrer(grid, marge=2):
    #on garde juste le carré qui contient l'agrégat (les FFT sont plus rapides sur un petit tableau)
    xs, ys = np.nonzero(grid)
    x0 = max(xs.min() - marge, 0)
    y0 = max(ys.min() - marge, 0)
    x1 = xs.max() + marge + 1
    y1 = ys.max() + marge + 1
    return grid[x0:x1, y0:y1].astype(float)


def autocorrelation(rho):
    #on veut C(dx, dy) = somme sur r' de rho(r') * rho(r' + (dx, dy))
    #le calcul direct coûte N_cases² opérations ; avec la FFT on utilise le théorème de Wiener-Khintchine :
    #la transformée de Fourier de l'autocorrélation est |TF(rho)|²
    #ATTENTION la FFT est PÉRIODIQUE : sans précaution, un point près du bord droit "voit" les points du bord gauche
    #comme s'ils étaient voisins. on évite ça en rajoutant des zéros (zero padding) pour doubler la taille :
    #alors un décalage ne peut jamais faire revenir l'agrégat sur lui-même
    nx, ny = rho.shape
    rho_grand = np.zeros((2 * nx, 2 * ny))
    rho_grand[:nx, :ny] = rho
    transformee = np.fft.fft2(rho_grand)
    puissance = np.abs(transformee) ** 2
    C = np.fft.ifft2(puissance).real
    #fftshift met le décalage (0, 0) au milieu du tableau
    C = np.fft.fftshift(C)
    return C


def moyenne_radiale(tableau, r_max):
    #on moyenne un tableau 2D sur les directions : pour chaque r entier, moyenne des cases à une distance
    #entre r - 0.5 et r + 0.5 du centre du tableau
    nx, ny = tableau.shape
    cx = nx // 2
    cy = ny // 2
    x, y = np.indices(tableau.shape)
    distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    numero_anneau = np.round(distance).astype(int)
    rayons = np.arange(1, r_max + 1)
    moyennes = []
    for r in rayons:
        dans_anneau = numero_anneau == r
        moyennes.append(tableau[dans_anneau].mean())
    return rayons, np.array(moyennes)


def correlation_densite(grid, r_max):
    #c(r) de l'équation 9 : c(r) = (1/N) somme sur r' de rho(r + r') rho(r'), moyennée sur les directions
    #sens physique : sachant qu'une case est occupée, c(r) est la probabilité qu'une case à distance r le soit aussi
    #pour un objet fractal, la masse dans un disque de rayon R autour d'une particule est
    #N(R) ~ intégrale de c(r) 2 pi r dr ~ R^(2 - A)  donc D = 2 - A  (équation 8 de l'article)
    rho = recadrer(grid)
    N = rho.sum()
    C = autocorrelation(rho) / N
    return moyenne_radiale(C, r_max)


def ajuster_loi_de_puissance(x, y, x_min, x_max):
    #régression linéaire de log(y) en fonction de log(x) entre x_min et x_max
    #renvoie (exposant, préfacteur) avec y ~ préfacteur * x^exposant
    garder = (x >= x_min) & (x <= x_max) & (y > 0)
    coeffs = np.polyfit(np.log(x[garder]), np.log(y[garder]), 1)
    return coeffs[0], np.exp(coeffs[1])


def rayon_giration(positions):
    x = positions[:, 0].astype(float)
    y = positions[:, 1].astype(float)
    return math.sqrt(x.var() + y.var())


def reproduire_table_1(n_agregats=6, n_particles=3000, grid_size=401):
    #l'article moyenne c(r) sur 6 agrégats de 2079 à 3609 particules et ajuste entre r = 3 et r = 27
    #il trouve A = 0.343 +- 0.004 donc D = 1.66, et par le rayon de giration D = 1.70 +- 0.02
    print("\n===== partie 1 : table I de l'article =====")
    r_max = 60
    toutes_les_correlations = []
    dimensions_rg = []
    rayons_giration = []
    #on garde les agrégats pour la partie 3 (facteur de structure)
    agregats = []
    for i in range(n_agregats):
        grid, radii, positions = simulator(grid_size, n_particles, graine=100 + i, bavard=False)
        agregats.append((grid, positions))
        rayons, c = correlation_densite(grid, r_max)
        toutes_les_correlations.append(c)
        dimensions_rg.append(dimension_rayon_giration(positions))
        rayons_giration.append(rayon_giration(positions))
        print(f"agrégat {i + 1}/{n_agregats} fini")

    toutes_les_correlations = np.array(toutes_les_correlations)
    c_moyen = toutes_les_correlations.mean(axis=0)
    #barres d'erreur = dispersion entre agrégats (comme dans l'article), PAS l'erreur sur la moyenne
    c_dispersion = toutes_les_correlations.std(axis=0)

    #exposant A pour chaque agrégat séparément, pour avoir une barre d'erreur sur A
    exposants = []
    for c in toutes_les_correlations:
        exposant, prefacteur = ajuster_loi_de_puissance(rayons, c, 3, 27)
        exposants.append(-exposant)
    exposants = np.array(exposants)
    A = exposants.mean()
    #erreur statistique sur la moyenne = écart-type / racine(nombre d'agrégats)
    erreur_A = exposants.std(ddof=1) / math.sqrt(n_agregats)
    exposant, prefacteur = ajuster_loi_de_puissance(rayons, c_moyen, 3, 27)

    dimensions_rg = np.array(dimensions_rg)
    print(f"corrélations      : A = {A:.3f} +- {erreur_A:.3f}  =>  D = 2 - A = {2 - A:.3f}    (article : A = 0.343 +- 0.004, D = 1.66)")
    print(f"rayon de giration : D = {dimensions_rg.mean():.3f} +- {dimensions_rg.std(ddof=1) / math.sqrt(n_agregats):.3f}"
          f"    (article : 1.70 +- 0.02)")
    print(f"ajustement de c(r) moyen : c(r) = {prefacteur:.2f} r^{exposant:.3f}    (article : 0.43 r^-0.34)")

    #figure 3 de l'article
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.errorbar(rayons, c_moyen, yerr=c_dispersion, fmt='o', ms=3, label=f'moyenne sur {n_agregats} agrégats')
    r_fit = np.linspace(3, 27, 50)
    ax.plot(r_fit, prefacteur * r_fit ** exposant, 'r-', label=f'{prefacteur:.2f} r^{exposant:.2f} (ajusté sur 3-27)')
    ax.axvline(np.mean(rayons_giration), color='gray', ls='--', label='rayon de giration moyen')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('r (mailles)')
    ax.set_ylabel('c(r)')
    ax.set_title('Corrélation densité-densité (figure 3 de l\'article)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure("correlation_table1.png"), dpi=120)
    plt.close()
    return agregats


#############################################################################
#  PARTIE 2 : UNIVERSALITÉ (probabilité de collage s < 1)
#############################################################################

def universalite_collage(n_particles=3000, grid_size=401):
    #l'article montre (équations 11 à 15) qu'une probabilité de collage s introduit une longueur lambda = 1/s
    #(en mailles). en dessous de lambda les particules ont le temps de pénétrer et de remplir les trous : densité
    #à peu près uniforme, c(r) à peu près constant. au dessus de lambda on retrouve l'instabilité de Mullins-Sekerka
    #et la même loi c(r) ~ r^(-0.34) : la dimension D ne dépend pas des détails microscopiques (= universalité)
    #
    #d'où vient lambda = 1/s, en 1 dimension (équations 11-12) : u(l) est la densité de marcheurs à la distance l
    #de la surface. en régime permanent, le flux qui colle (s * u(0)) doit être égal au flux qui arrive par diffusion
    #(u(1) - u(0)), donc s u(0) = du/dl. la surface absorbe "comme si" elle était une surface parfaitement
    #absorbante placée à une distance lambda = 1/s derrière : u(l) ~ (l + lambda) près de la surface
    #
    #problème potentiel : il faut que l'agrégat soit beaucoup plus grand que lambda pour voir la loi de puissance
    #(pour s = 0.1, lambda = 10 mailles et l'agrégat de 3000 particules fait ~ 50 mailles de rayon : c'est juste)
    print("\n===== partie 2 : universalité =====")
    cas = [
        ("s = 1 (DLA)", dict(proba_collage=1.0)),
        ("s = 0.5", dict(proba_collage=0.5)),
        ("s = 0.1", dict(proba_collage=0.1)),
        ("t = 0.5 (s = t^(3-B))", dict(parametre_t=0.5)),
        ("t = 0.1 (s = t^(3-B))", dict(parametre_t=0.1)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    ax_c = axes[5]
    ax_compense = axes[6]
    axes[7].axis('off')
    r_max = 60
    for numero, (nom, parametres) in enumerate(cas):
        grid, radii, positions = simulator(grid_size, n_particles, graine=7, bavard=False, **parametres)
        rayons, c = correlation_densite(grid, r_max)
        exposant, prefacteur = ajuster_loi_de_puissance(rayons, c, 10, 35)
        D_rg = dimension_rayon_giration(positions, n_min=300)
        print(f"{nom:24s} : pente de c(r) entre 10 et 35 = {exposant:.3f}  (D = {2 + exposant:.2f}),"
              f"  D rayon de giration (n > 300) = {D_rg:.2f}")
        #image de l'agrégat
        ax = axes[numero]
        ax.imshow(recadrer(grid).T, origin='lower', cmap='binary', interpolation='nearest')
        ax.set_title(nom)
        ax.set_xticks([])
        ax.set_yticks([])
        #c(r)
        ax_c.loglog(rayons, c, 'o-', ms=3, label=nom)
        #courbe "compensée" : on multiplie par r^0.34. là où c(r) ~ r^(-0.34), la courbe devient HORIZONTALE
        #c'est beaucoup plus facile à juger à l'oeil qu'une pente sur un graphe log-log
        ax_compense.semilogx(rayons, c * rayons ** 0.34, 'o-', ms=3, label=nom)
    r = np.linspace(5, 50, 10)
    ax_c.loglog(r, 0.6 * r ** -0.34, 'k--', label='pente -0.34')
    ax_c.set_xlabel('r')
    ax_c.set_ylabel('c(r)')
    ax_c.set_title('c(r) : plat sous lambda = 1/s, puis même pente')
    ax_c.legend(fontsize=8)
    ax_compense.set_xlabel('r')
    ax_compense.set_ylabel('c(r) * r^0.34')
    ax_compense.set_title('horizontal = même loi que la DLA')
    plt.tight_layout()
    plt.savefig(chemin_figure("universalite_collage.png"), dpi=120)
    plt.close()


#############################################################################
#  PARTIE 3 : FACTEUR DE STRUCTURE S(q)
#############################################################################

def facteur_de_structure(grid, taille_boite=512):
    #S(q) = (1/N) |somme sur les particules de exp(i q.r)|²  (équation 32, à la normalisation près)
    #c'est (à 1 près, voir plus bas) la transformée de Fourier de la fonction de corrélation, donc si c(r) ~ r^(-A)
    #alors en 2D S(q) ~ q^(A - 2) = q^(-D)  dans le domaine 1/R_g << q << 1/maille
    #(c'est ce qu'on mesure en diffusant des rayons X ou des neutrons sur des agrégats réels)
    #on met l'agrégat dans une boîte de taille FIXE (plus grande que l'agrégat) pour que tous les agrégats
    #aient les mêmes valeurs de q et qu'on puisse les moyenner
    rho = recadrer(grid)
    N = rho.sum()
    nx, ny = rho.shape
    if max(nx, ny) > taille_boite:
        raise ValueError("l'agrégat est plus grand que la boîte, augmenter taille_boite")
    rho_grand = np.zeros((taille_boite, taille_boite))
    rho_grand[:nx, :ny] = rho
    S = np.abs(np.fft.fftshift(np.fft.fft2(rho_grand))) ** 2 / N
    #moyenne radiale : l'anneau numéro k correspond à q = 2 pi k / taille_boite
    numeros, S_radial = moyenne_radiale(S, taille_boite // 2 - 1)
    q = 2 * math.pi * numeros / taille_boite
    return q, S_radial


def mesure_facteur_de_structure(agregats):
    #ATTENTION deux pièges rencontrés en écrivant cette partie :
    #1) pour UN SEUL agrégat, S(q) est très bruité (des "tavelures" : les interférences entre toutes les branches
    #   donnent des pics et des creux aléatoires). il faut moyenner sur plusieurs agrégats, comme l'article le fait
    #   pour c(r). on réutilise les agrégats de la partie 1
    #2) le terme i = j de la double somme vaut 1 : S(q) = 1 + (1/N) somme sur i différent de j de exp(i q.(ri - rj))
    #   la loi de puissance q^(-D) ne concerne QUE la deuxième partie (les paires). quand S ne vaut que quelques
    #   unités (q ~ 0.5), ce 1 n'est pas négligeable et aplatit la courbe : on trouvait D ~ 1.35 au lieu de ~ 1.7
    #   donc on ajuste S(q) - 1
    #problème potentiel restant : sur le réseau, S - 1 devient négatif pour q > ~1.5 (deux particules ne peuvent
    #pas être à moins d'une maille l'une de l'autre) et le domaine utilisable est étroit (moins d'une décade),
    #la pente dépend du domaine choisi à ~ +-0.1 près : c'est une méthode moins précise que c(r)
    print("\n===== partie 3 : facteur de structure =====")
    tous_les_S = []
    rayons_giration = []
    for grid, positions in agregats:
        q, S = facteur_de_structure(grid)
        tous_les_S.append(S)
        rayons_giration.append(rayon_giration(positions))
    S = np.mean(tous_les_S, axis=0)
    Rg = np.mean(rayons_giration)
    q_min = 5 / Rg
    q_max = 0.7
    pente_brute, prefacteur_brut = ajuster_loi_de_puissance(q, S, q_min, q_max)
    pente, prefacteur = ajuster_loi_de_puissance(q, S - 1, q_min, q_max)
    print(f"S(q)     ~ q^{pente_brute:.3f}  (sans enlever le terme i = j : faux)")
    print(f"S(q) - 1 ~ q^{pente:.3f}  =>  D = {-pente:.2f}   (ajusté entre q = {q_min:.3f} et {q_max})")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(q, S, '.', ms=3, color='gray', label='S(q)')
    positif = S - 1 > 0
    ax.loglog(q[positif], (S - 1)[positif], '.', ms=3, label='S(q) - 1')
    q_fit = np.logspace(np.log10(q_min), np.log10(q_max), 20)
    ax.loglog(q_fit, prefacteur * q_fit ** pente, 'r-', label=f'pente {pente:.2f}')
    ax.axvline(1 / Rg, color='gray', ls='--', label='1 / Rg')
    ax.set_xlabel('q (1/maille)')
    ax.set_ylabel('S(q)')
    ax.set_title(f'Facteur de structure (moyenne sur {len(agregats)} agrégats)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure("facteur_structure.png"), dpi=120)
    plt.close()


#############################################################################
#  PARTIE 4 : ÉCRANTAGE
#############################################################################

def mesure_harmonique(grid, n_sondes, graine=0):
    #on lance n_sondes particules sur l'agrégat FIGÉ (on ne les ajoute pas) et on compte où elles s'arrêtent
    #le nombre d'arrivées sur chaque site du périmètre, divisé par n_sondes, est la probabilité de croissance
    #de ce site (en maths on l'appelle la "mesure harmonique" de l'agrégat)
    random.seed(graine)
    grid_size = grid.shape[0]
    c = grid_size // 2
    xs, ys = np.nonzero(grid)
    rmax = np.sqrt((xs - c) ** 2 + (ys - c) ** 2).max()
    r_spawn = rmax + 5
    r_kill = 20 * r_spawn
    probas_cumulees = probabilites_des_pas(0.0, 0.0)
    arrivees = np.zeros(grid.shape)
    n_arrivees = 0
    while n_arrivees < n_sondes:
        resultat = lancer_une_particule(grid, None, None, c, rmax, r_spawn, r_kill, probas_cumulees,
                                        0.0, 0.0, 1.0, None, True)
        if resultat is None:
            continue
        x, y = resultat
        arrivees[x, y] += 1
        n_arrivees += 1
    return arrivees / n_sondes


def ecrantage(n_particles=3000, n_sondes=20000, grid_size=401):
    print("\n===== partie 4 : écrantage =====")
    grid, radii, positions = simulator(grid_size, n_particles, graine=21, bavard=False)
    c = grid_size // 2

    #figure 1b de l'article : où sont les particules de la deuxième moitié ?
    moitie = len(positions) // 2
    premiere = positions[:moitie]
    deuxieme = positions[moitie:]
    r_premiere = np.sqrt(((premiere - c) ** 2).sum(axis=1))
    r_deuxieme = np.sqrt(((deuxieme - c) ** 2).sum(axis=1))
    rayon_premiere_moitie = r_premiere.max()
    fraction_dedans = np.mean(r_deuxieme < 0.5 * rayon_premiere_moitie)
    print(f"particules de la 2e moitié arrivées à moins de la moitié du rayon de la 1re moitié : {100 * fraction_dedans:.1f} %")

    #mesure harmonique
    p = mesure_harmonique(grid, n_sondes)
    perimetre = p > 0
    xs, ys = np.nonzero(perimetre)
    r_sites = np.sqrt((xs - c) ** 2 + (ys - c) ** 2)
    p_sites = p[perimetre]
    rmax = radii.max()
    print(f"{perimetre.sum()} sites du périmètre touchés au moins une fois sur {n_sondes} sondes")
    print(f"probabilité de croissance dans la moitié intérieure (r < rmax/2) : {p_sites[r_sites < rmax / 2].sum():.4f}")
    print(f"probabilité de croissance dans le quart extérieur (r > 3 rmax/4) : {p_sites[r_sites > 0.75 * rmax].sum():.3f}")
    #problème potentiel : les sites très écrantés ont une probabilité < 1/n_sondes et ne sont jamais touchés,
    #donc on ne voit pas la queue de la distribution (il faudrait résoudre l'équation de Laplace, voir laplace_dla.py)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    #a) première moitié / deuxième moitié
    ax = axes[0]
    ax.plot(premiere[:, 0], premiere[:, 1], 's', ms=1.5, color='tab:blue', label='1re moitié')
    ax.plot(deuxieme[:, 0], deuxieme[:, 1], 's', ms=1.5, color='tab:orange', label='2e moitié')
    ax.set_aspect('equal')
    ax.legend(markerscale=4)
    ax.set_title('écrantage (figure 1b de l\'article)')
    #b) carte des probabilités de croissance
    ax = axes[1]
    carte = np.full(grid.shape, np.nan)
    carte[perimetre] = np.log10(p_sites)
    image = recadrer(grid)
    xs_a, ys_a = np.nonzero(grid)
    x0, y0 = max(xs_a.min() - 2, 0), max(ys_a.min() - 2, 0)
    ax.imshow(image.T, origin='lower', cmap='Greys', vmax=3, interpolation='nearest')
    morceau = carte[x0:x0 + image.shape[0], y0:y0 + image.shape[1]]
    im = ax.imshow(morceau.T, origin='lower', cmap='inferno', interpolation='nearest')
    plt.colorbar(im, ax=ax, label='log10(probabilité de croissance)')
    ax.set_title('où arrivent les particules')
    ax.set_xticks([])
    ax.set_yticks([])
    #c) probabilité de croissance cumulée en fonction du rayon, comparée à la masse cumulée
    ax = axes[2]
    ordre = np.argsort(r_sites)
    ax.plot(r_sites[ordre] / rmax, np.cumsum(p_sites[ordre]), label='probabilité de croissance cumulée')
    r_tri = np.sort(radii)
    ax.plot(r_tri / rmax, np.arange(1, len(r_tri) + 1) / len(r_tri), label='masse cumulée')
    ax.set_xlabel('r / rmax')
    ax.set_ylabel('fraction à l\'intérieur de r')
    ax.set_title('la croissance se fait à l\'extérieur')
    ax.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure("ecrantage.png"), dpi=120)
    plt.close()
    return grid, p


if __name__ == "__main__":
    agregats = reproduire_table_1()
    universalite_collage()
    mesure_facteur_de_structure(agregats)
    ecrantage()
