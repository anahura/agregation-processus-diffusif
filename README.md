# Agrégation limitée par la diffusion (DLA)

Simulations autour de l'article de T. A. Witten et L. M. Sander, *Diffusion-limited aggregation*, Phys. Rev. B **27**, 5686 (1983) (le PDF est dans le dépôt). Le but est de reproduire les mesures de l'article, puis de pousser le modèle plus loin : obstacles, courant, analogie électrostatique, 3D, gélification.

Les résultats chiffrés ci-dessous sont ceux obtenus en lançant les scripts tels qu'ils sont dans le dépôt (graines aléatoires fixées). Les incertitudes sont des erreurs statistiques sur quelques agrégats seulement. Quand un résultat ne colle pas avec l'article, c'est écrit, avec l'explication qu'on pense être la bonne.

## Contenu

| fichier | ce qu'il fait | durée |
|---|---|---|
| `premier_code.py` | DLA de base (version corrigée, voir la note en bas du fichier pour les bugs de la première version) | ~10 s |
| `code_courant.py` | DLA avec un courant (marche biaisée) | ~10 s |
| `code_obstacles.py` | moteur complet : obstacles + courant + probabilité de collage `s` + modèle `t`. Les autres scripts l'importent | ~1,5 min pour les 4 configurations, +15 min pour l'étude du milieu poreux |
| `analyse_dla.py` | mesures de l'article : c(r), table I, universalité (s, t), facteur de structure S(q), écrantage | ~2 min |
| `laplace_dla.py` | analogie électrostatique : marcheurs contre équation de Laplace, modèle η (Eden → DLA) | ~6 min |
| `dla_3d.py` | DLA en 3D, projection et coupe | ~2 min |
| `gelification.py` | gélification avec plusieurs germes (section IV de l'article) | ~1,5 min |
| `figures/` | toutes les figures produites par les scripts | |
| `rapport/` | rapport LaTeX complet (`main.tex`, `bibliography.bib`, figures) et sa version compilée `rapport.pdf` | |

Il faut `numpy`, `matplotlib` et `scipy`. Chaque fichier se lance avec `python3 nom_du_fichier.py` depuis la racine du dépôt.

## 1. Le modèle et l'accélération des simulations

Une graine est au centre. On lâche une particule sur un cercle qui entoure l'agrégat, elle fait une marche aléatoire sur le réseau carré (4 directions) et s'arrête dès qu'un de ses 4 voisins est occupé. On recommence.

Trois points techniques sur lesquels on s'est trompé au début (détails dans les commentaires de `premier_code.py`) :

- **Le cercle de destruction doit être loin.** S'il est juste derrière le cercle d'injection, presque toutes les particules meurent. Les seules qui survivent sont celles nées en face de la pointe la plus avancée, et l'agrégat part d'un seul côté. L'article met ce cercle à 2 fois le rayon de l'agrégat (et vérifie qu'à 3 fois rien ne change). Nous, on le met à 20 fois.
- **Injecter uniformément sur un cercle est exact.** La probabilité h(z) qu'un marcheur parti de z touche telle partie de l'agrégat est une fonction harmonique bornée à l'extérieur de l'agrégat. En 2D, la moyenne d'une telle fonction sur n'importe quel cercle centré qui entoure l'agrégat vaut sa limite à l'infini. Partir uniformément du cercle revient donc exactement à venir de l'infini. Ça suppose que le cercle entoure tout ce qui gêne la diffusion, **obstacles compris** (voir partie 3).
- **Les grands sauts (astuce de Meakin).** Si aucun site occupé n'est à moins de ℓ de la particule, le point où la marche sort du cercle de rayon ℓ est uniforme (symétrie de rotation). On y place donc directement la particule. Avec un courant, ce point de sortie n'est plus uniforme mais suit une loi de von Mises de paramètre κ = εℓ. La justification passe par Girsanov et est détaillée dans `code_courant.py`. On l'a vérifiée contre la marche pas à pas : l'écart sur ⟨cos θ⟩ est ≤ 0,02.

![DLA de base](figures/dla_base.png)

L'histogramme des rayons suit dN/dr = D·A·r^(D−1) (courbe rouge, sans paramètre libre) jusqu'à environ rmax/2. Au-delà, l'agrégat n'est pas encore rempli.

## 2. Ce que l'article mesure, et ce qu'on trouve (`analyse_dla.py`)

### Fonction de corrélation et dimension (figure 3 et table I de l'article)

c(r) = (1/N) Σ ρ(r+r')ρ(r'), moyennée sur les directions, est la probabilité qu'un site à distance r d'une particule soit occupé. La masse dans un disque de rayon R autour d'une particule vaut N(R) ~ ∫c(r) r dr ~ R^(2−A), donc **D = 2 − A** (éq. 8). On calcule c(r) par FFT (théorème de Wiener–Khintchine). Il faut doubler la taille du tableau avec des zéros, sinon la FFT, périodique, fait « voir » à l'agrégat sa propre copie de l'autre côté.

| mesure | article | nos simulations (6 agrégats de 3000 particules) |
|---|---|---|
| A (ajusté sur r = 3–27) | 0,343 ± 0,004 | 0,352 ± 0,015 |
| D = 2 − A | 1,66 | 1,65 |
| c(r) | 0,43 r^−0,34 | 0,44 r^−0,35 |
| D par le rayon de giration | 1,70 ± 0,02 | 1,69 ± 0,02 |
| D par S(q) − 1 (mêmes 6 agrégats, voir ci-dessous) | | 1,71 (± ~0,1 selon le domaine) |

![corrélation](figures/correlation_table1.png)

**Facteur de structure.** S(q) = (1/N)|Σ e^{iq·r}|² ~ q^−D (éq. 32). On s'est trompé deux fois avant de trouver la bonne méthode :

1. Sur un seul agrégat, S(q) est très bruité (des tavelures, c'est-à-dire des interférences entre branches). Il faut moyenner sur plusieurs agrégats.
2. Le terme i = j de la double somme vaut 1 et ne suit pas la loi de puissance. Ajuster S directement donnait D ≈ 1,4. Ajuster S − 1 donne D ≈ 1,7.

Le domaine utilisable est étroit (q ∈ [5/Rg, 0,7]), et la pente varie d'environ ±0,1 selon les bornes. C'est la mesure la moins précise des trois.

![S(q)](figures/facteur_structure.png)

### Universalité : probabilité de collage s < 1 (figures 5 à 8 de l'article)

Si la particule ne colle qu'avec la probabilité s, l'éq. 12 de l'article donne, en régime permanent, s·u(0) = du/dl à la surface. Tout se passe comme si la surface absorbait parfaitement mais était reculée de **λ = 1/s** mailles. En dessous de λ, les particules ont le temps de remplir les creux et la densité est presque uniforme. Au-dessus, l'instabilité revient et on doit retrouver le même D.

| cas | pente de c(r) entre 10 et 35 mailles (3000 particules) |
|---|---|
| s = 1 | −0,32 |
| s = 0,5 | −0,35 |
| s = 0,1 | −0,50 |
| t = 0,5 (s = t^(3−B)) | −0,42 |
| t = 0,1 | −0,69 (agrégat compact) |

Pour s = 0,1 et t = 0,1, λ (10 mailles, et même 100 pour une pointe du modèle t = 0,1 puisque s = t² = 0,01) est comparable à la taille de l'agrégat. On n'est donc pas encore dans le régime en loi de puissance, et la pente « mesurée » est celle de la coupure de bord. Pour vérifier vraiment, on a fait un agrégat de **25 000 particules avec s = 0,1** (rmax ≈ 240) :

| domaine de r | 2–8 | 10–35 | **20–60** | 30–90 | 40–120 |
|---|---|---|---|---|---|
| pente de c(r) | −0,25 | −0,30 | **−0,34** | −0,37 | −0,46 |

On voit d'abord des branches épaissies (pente faible sous λ), puis on retrouve la pente de la DLA (−0,34) au-dessus de ~2λ, avant la coupure de bord. C'est exactement ce que dit l'article. Ce calcul (3 min) n'est pas dans les scripts : il suffit d'appeler `simulator(901, 25000, proba_collage=0.1)` puis `correlation_densite`.

![universalité](figures/universalite_collage.png)

### Écrantage (figure 1b de l'article)

- Seulement **0,3 %** des particules de la deuxième moitié de la croissance arrivent à moins de la moitié du rayon de la première moitié : l'intérieur est gelé.
- En lançant 20 000 particules-sondes sur un agrégat figé (sans les ajouter), la moitié intérieure (r < rmax/2) ne reçoit qu'environ **1 %** des particules, et le quart extérieur près de **50 %**.

![écrantage](figures/ecrantage.png)

## 3. Obstacles (`code_obstacles.py`)

Les obstacles sont des cases où les particules ne peuvent pas aller et où elles ne collent pas. Un pas vers un obstacle est **refusé** : la particule reste sur place. Avec cette règle, la marche reste symétrique (la probabilité d'aller de a vers b égale celle de b vers a), donc sans agrégat la densité reste uniforme : c'est une paroi qui bloque sans attirer ni repousser. Les sauts rapides sont limités par la distance au plus proche obstacle, calculée une fois pour toutes avec `scipy.ndimage.distance_transform_edt`.

**Point important :** le cercle d'injection doit entourer les obstacles. Sinon, pour un agrégat dans une cage, des particules naîtraient à l'intérieur de la cage. On prend r_spawn = max(rmax + 5, R_obstacles + 3).

Quatre configurations :
- **un rocher**, qui fait une ombre ;
- **une cage avec une ouverture** : l'agrégat sort par l'ouverture puis pousse dehors, et l'intérieur de la cage reste presque vide ;
- **un mur avec une fente, plus un courant** dirigé vers le mur : l'agrégat passe par la fente puis s'étale contre le mur, face au courant ;
- **un milieu poreux aléatoire.**

![obstacles](figures/obstacles.png)

**Milieu poreux.** Ci-dessous, D (rayon de giration, 3 tirages de 1500 particules, obstacles dans un disque de rayon 70) en fonction de la densité d'obstacles. Au-delà de la densité 0,407, les cases libres ne percolent plus (seuil de percolation de sites du réseau carré, p_c = 0,5927 pour les cases libres). La graine se retrouve alors enfermée et l'agrégat ne peut plus grandir.

| densité d'obstacles | 0 | 0,10 | 0,20 | 0,30 | 0,35 | 0,38 |
|---|---|---|---|---|---|---|
| D | 1,76 ± 0,04 | 1,66 ± 0,03 | 1,71 ± 0,03 | 1,57 ± 0,06 | 1,69 ± 0,07 | 1,46 ± 0,06 |

Jusqu'à 0,35, on ne voit pas de tendance nette au-dessus du bruit. Les agrégats sont petits (rayon ~50–70) et le D par rayon de giration varie de ±0,1 d'un tirage à l'autre. Près du seuil (0,38), D baisse nettement : l'espace libre est lui-même un réseau de chemins tortueux et l'agrégat ne peut pas être plus « épais » que lui. Pour conclure proprement, il faudrait plus de tirages et des milieux plus grands (et c'est déjà le calcul le plus long du dépôt).

![poreux](figures/obstacles_poreux_dimension.png)

## 4. Courant (`code_courant.py`)

On biaise chaque pas : p(d) = (1 + ε d·u)/4. La dérive vaut ε/2 maille par pas, et la longueur de croisement est l_c = D_diff/v = 1/(2ε). L'agrégat pousse **contre** le courant, et le D mesuré par le rayon de giration augmente avec ε (1,75 → 1,97 pour ε = 0 → 0,6, sur 4000 particules). Le box-counting ne donne pas la même valeur (1,51 → 1,67) : à cette taille, l'agrégat est anisotrope et en plein changement de régime, donc on ne donne pas de valeur asymptotique.

![courant](figures/courant_comparaison.png)

Deux approximations sont signalées dans le code :
- l'injection reste uniforme sur le cercle, ce qui n'est exact que sans courant ;
- pour ε proche de 1, la diffusion devient anisotrope sur le réseau.

## 5. Analogie électrostatique (`laplace_dla.py`)

**Le lien (éq. 2–3).** La densité de marcheurs u vérifie u(x, k+1) = moyenne de u sur les voisins. Comme l'agrégat grandit très lentement, on peut oublier ∂u/∂t : u est harmonique, nulle sur les sites absorbants et égale à 1 loin. La probabilité de croissance d'un site du périmètre est le flux qui y entre, v(x) = ¼ Σ u(voisins). C'est le champ électrique autour d'un conducteur, et les pointes, où le champ est fort, poussent plus vite.

**Instabilité de Mullins–Sekerka (éq. 4–6), dérivation complète.** On perturbe un disque : r = R + δ cos mθ. À l'extérieur, la solution de Laplace qui a la bonne symétrie est u = A ln r + B + C r^−m cos mθ. On impose u = 0 sur la surface et on développe au premier ordre en δ :

A ln R + B + (Aδ/R) cos mθ + C R^−m cos mθ = 0.

D'où A ln R + B = 0 et C = −Aδ R^(m−1). La vitesse normale est ∂u/∂r évaluée sur la surface :

∂u/∂r = A/r − mC r^(−m−1) cos mθ ≈ A/R − (Aδ/R²) cos mθ + m(Aδ/R²) cos mθ = A/R + (m−1)(Aδ/R²) cos mθ.

Donc dR/dt = A/R et dδ/dt = (m−1)Aδ/R², ce qui donne (δ̇/δ)/(Ṙ/R) = m − 1. Une perturbation de mode m ≥ 3 grandit plus vite que le rayon : la forme ronde est instable.

**Vérification numérique.** On résout Laplace par sur-relaxation (SOR rouge-noir) autour d'un agrégat de 2000 particules, avec u = 0 sur l'agrégat **et** son périmètre. C'est la règle exacte de l'article : les marcheurs s'arrêtent sur le périmètre. Avec u = 0 seulement sur l'agrégat, on décrirait des marcheurs qui collent en entrant dans l'agrégat, ce qui était la règle de notre toute première version. On compare v(x) à la proportion de 100 000 particules-sondes qui arrivent sur chaque site :
- sur les 449 sites touchés au moins 20 fois, l'écart relatif a une moyenne de +0,02 et un écart-type de 0,135 ;
- le seul bruit de comptage en donnerait 0,108 ;
- l'excès restant est compatible avec le cercle extérieur, placé seulement à 1,9 rmax au lieu de l'infini.

Laplace donne aussi les probabilités des sites trop écrantés pour être jamais atteints par les sondes : 153 sites sur 1649 sont sous 10^−9. Un piège ici : avec une tolérance de relaxation de 10^−10, l'histogramme montrait un pic vers 10^−11, qui se déplaçait vers 10^−14 avec une tolérance de 10^−13. Ce pic est la précision du calcul, pas de la physique, et on ne trace que les valeurs au-dessus de 10^−11.

![laplace](figures/laplace_contre_marcheurs.png)

**Modèle η (Niemeyer, Pietronero, Wiesmann 1984).** La probabilité de croissance est proportionnelle à u^η. η = 0 donne le modèle d'**Eden** (les « growing animals » de l'article, tous les sites du périmètre équiprobables), η = 1 donne la DLA, η > 1 favorise encore plus les pointes.

| η | 0 (Eden) | 0,5 | 1 (DLA) | 2 | 4 |
|---|---|---|---|---|---|
| particules | 2374 | 1205 | 594 | 352 | 110 |
| D (masse-rayon) | 1,98 | 1,81 | 1,68 | 1,39 | 1,10 |
| D (rayon de giration) | 2,18 | 1,79 | 1,66 | 1,34 | 1,16 |

D décroît continûment avec η. À η = 4, l'agrégat devient presque une ligne qui part d'un seul côté. C'est exactement l'allure de notre toute première version buggée : en ne laissant survivre que les particules nées en face de la pointe la plus avancée, le cercle de destruction trop proche favorisait énormément les pointes, comme un grand η.

Pour Eden, le rayon de giration donne D ≈ 2,2 > 2, ce qui est impossible dans le plan. La cause : dans Eden, les trous intérieurs continuent à se boucher pendant la croissance, donc n grandit plus vite que Rg². C'est un effet transitoire, et la méthode masse-rayon donne bien ≈ 2. Les agrégats sont petits (le Laplace est recalculé à chaque particule) : à prendre comme une tendance, pas comme des valeurs précises.

![eta](figures/modele_eta.png)

## 6. Trois dimensions (`dla_3d.py`)

| mesure | attendu | trouvé (20 000 particules) |
|---|---|---|
| D (rayon de giration) | 2,51 ± 0,06 (Meakin, cité par l'article) | 2,51 |
| D (masse-rayon, r < rmax/2) | | 2,31 (sous-estime, comme en 2D) |
| coupe par un plan (tranche de 5 mailles) | D − 1 ≈ 1,5 (même exposant A, section IV) | 1,46 |
| densité projetée σ(R) dans le disque R/2 | ~ R^(D−2) = R^0,5 | R^0,38 ; σ passe de 2,2 à 3,8 particules par colonne |

La projection d'un objet de dimension D > 2 devient opaque. On le voit (σ augmente, et la projection couvre ~79 % du disque central), mais lentement, puisque σ ne grandit que comme R^0,5. L'exposant mesuré (0,38) est plus faible que prévu sur cette gamme de tailles (R de 16 à 77). Le box-counting de la projection, qui donne ≈ 1,76, n'est pas un bon test pour la même raison.

![3D](figures/dla_3d.png)

## 7. Gélification (`gelification.py`) : un résultat négatif honnête

**L'argument de l'article (éq. 36).** Des agrégats nés de germes de concentration c0 se touchent quand c0 R^d ≈ 1. Chacun contient R^D particules, d'où c_gel ≈ R^(D−d) = c0^(1−D/d) ≈ c0^0,145 en 2D.

**Modèle A : monomères lâchés un par un, uniformément.** On mesure c_gel ~ c0^0,057, avec c_gel ≈ 0,4–0,57, ce qui correspond à une dimension effective de 1,89. Un monomère peut apparaître dans un fjord d'un agrégat déjà grand et le remplir : les agrégats deviennent compacts.

**Modèle B : tous les monomères diffusent en même temps** (la vraie physique d'une solution, vectorisé avec numpy). Une zone appauvrie se forme autour de chaque agrégat et la structure DLA est préservée. Mais deux agrégats voisins s'écrantent mutuellement : la région entre eux est vidée avant d'être comblée.

| germes (boîte 150×150, c = 0,3) | 6 | 25 | 100 |
|---|---|---|---|
| amas séparés à la fin | 4 | 22 | 90 |
| gel | oui | non | non |

Avec 6 germes, les quelques gros amas touchent les murs de la boîte et la traversent : c'est un effet de boîte finie plus qu'un gel. Avec 25 ou 100 germes, presque aucun agrégat n'en touche un autre, alors que toute la masse est déposée.

Le premier essai de ce modèle avait deux bugs, signalés dans le code :
- deux marcheurs pouvaient coller sur la même case au même pas, ce qui faisait perdre ~10 % de la masse ;
- un marcheur « perdant » entouré de cases pleines bloquait la simulation.

**Conclusion.** Avec des agrégats fixes qui grandissent par DLA, l'hypothèse « ils s'interpénètrent quand c0 R^d ≈ 1 » n'est pas vérifiée. Dans un vrai gel, les agrégats diffusent eux-mêmes et se collent entre eux (agrégation amas-amas, DLCA, Meakin et Kolb–Botet–Jullien 1983), ce qu'on ne simule pas ici. Autre difficulté : l'exposant 0,145 est si petit que c_gel ≪ 1 demanderait des c0 inaccessibles (c0 ~ 10^−9 pour c_gel ~ 0,05).

![gel](figures/gelification.png)

## 8. Ce qui n'est pas fait (pistes)

- **Réseau triangulaire et DLA hors réseau** (figure 4 et table I de l'article), pour tester l'universalité vis-à-vis du réseau.
- **Spectre multifractal de la mesure harmonique.** La partie 5 montre que les probabilités de croissance couvrent plus de 9 décades. Les moments Σ p_i^q ~ R^(−τ(q)) en sont la suite naturelle.
- **Loi de croissance dans le temps N ~ t^(D/(D−1))** (éq. 35). Elle demande un vrai temps physique, avec des marcheurs simultanés à concentration constante, ce qui ressemble au modèle B de la partie 7.
- **Agrégation amas-amas (DLCA)**, pour une gélification réaliste.
