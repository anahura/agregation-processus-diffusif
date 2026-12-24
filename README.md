# Agrégation limitée par la diffusion (DLA)

Projet de physique numérique (M1, PF2AY020) autour de l'article de T. A. Witten et L. M. Sander, *Diffusion-limited aggregation*, Phys. Rev. B **27**, 5686 (1983).

Le but est de reproduire les principaux résultats de l'article en 2D, puis d'étendre le modèle : courant de dérive, obstacles réfléchissants, vérification de l'analogie électrostatique (Laplace), extension 3D et gélification multi-germes.

## Contenu du dépôt

Chaque script est autonome et se lance directement avec `python3 <script>.py` depuis la racine du dépôt :

- `import numpy as np.py` : première version brute du code (conservée comme point de comparaison pour la partie débogage du rapport)
- `premier_code.py` : DLA 2D avec sauts adaptatifs, calcul de la dimension fractale (masse-rayon, rayon de giration, box-counting), fonction de corrélation `c(r)` moyennée sur 6 agrégats et test de probabilité de collage `s < 1`
- `code_courant.py` : DLA 2D avec marche aléatoire biaisée par un courant
- `code_obstacles.py` : DLA 2D avec obstacles réfléchissants (rocher, cage ouverte, mur avec fente + courant, milieu poreux aléatoire)
- `laplace_dla.py` : étude de l'écrantage (sondes sur agrégat figé) et comparaison avec la résolution de l'équation de Laplace par méthode de Jacobi
- `dla_3d.py` : DLA 3D sur réseau cubique, projection `(x, y)` et coupe
- `gelification.py` : gélification à plusieurs germes (modèle A séquentiel vs modèle B simultané)
- `figures/` : figures générées par les scripts
- `rapport/` : rapport LaTeX (`main.tex`, `bibliography.bib`, figures) et PDF compilé (`rapport.pdf`)

## Dépendances

- `numpy`
- `matplotlib`
- `scipy` (utilisé uniquement dans `gelification.py` pour `scipy.ndimage.label`)
