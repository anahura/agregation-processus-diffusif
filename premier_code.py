import numpy as np
import random

def simulator(grid_size, n_particles):
    grid = np.zeros((grid_size, grid_size))
    grid_center = grid_size // 2
    #on place une particule au centre de la grille
    grid[grid_center, grid_center] = 1
    rayons = []
    rmax = 1.0
    #on définit les bords du système
    for i in range(1, n_particles):
        #cercle d'injection et de desctruction
        r_spawn = rmax + 4.0
        r_kill = 20.0 * r_spawn
        #on tire un angle aléatoire pour la particule
        theta = random.uniform(0, 2 * np.pi)
        #on tire un rayon aléatoire pour la particule
        r = r_spawn
        #on calcule les coordonnées de la particule
        x = int(grid_center + r * np.cos(theta))
        y = int(grid_center + r * np.sin(theta))
        #on vérifie que la particule est dans les limites de la grille
        if x < 0 or x >= grid_size or y < 0 or y >= grid_size:
            continue
        #on fait bouger la particule jusqu'à ce qu'elle atteigne le centre ou qu'elle sorte de la grille
        while True:
            #on tire un angle aléatoire pour le mouvement de la particule
            theta = random.uniform(0, 2 * np.pi)
            # on fait bouger la particule via mouvement brownien (marche aléatoire)
            x_new = x + random.randint(-1, 1)
            y_new = y + random.randint(-1, 1)
            #on vérifie que la particule est dans les limites de la grille
            if x_new < 0 or x_new >= grid_size or y_new < 0 or y_new >= grid_size:
                break
            #on vérifie si la particule est proche du centre
            if np.sqrt((x - grid_center) ** 2 + (y - grid_center) ** 2) <= 1.0:
                grid[x, y] = 1
                r_colle = np.sqrt((x - grid_center) ** 2 + (y - grid_center) ** 2)
                rayons.append(r_colle)
                rmax = max(rmax, r_colle)
                break
            d = np.sqrt((x - grid_center) ** 2 + (y - grid_center) ** 2)
            if d >= r_kill:
                break
            # grand saut adaptatif quand on est loin de l'agregat
            longueur = d - rmax - 2
            if longueur >= 2:
                theta = random.uniform(0, 2 * np.pi)
                x = int(x + longueur * np.cos(theta))
                y = int(y + longueur * np.sin(theta))
                continue
            #test des 4 voisins occupes (regle de witten et sander)
            if grid[x + 1, y] == 1 or grid[x - 1, y] == 1 or grid[x, y + 1] == 1 or grid[x, y - 1] == 1:
                grid[x, y] = 1
                r_colle = np.sqrt((x - grid_center) ** 2 + (y - grid_center) ** 2)
                rayons.append(r_colle)
                rmax = max(rmax, r_colle)
                break
            #on met à jour les coordonnées de la particule
            x, y = x_new, y_new
            #on retourne la grille et les rayons des particules
    return grid, np.array(rayons)

def dim_masse(radii):
    #on calcule la dimension fractale via la methode masse-rayon
    rmax = np.max(radii)
    rmin = np.min(radii[radii > 0])
    n_boxes = []
    box_sizes = []
    for box_size in np.logspace(np.log10(3.0), np.log10(0.5 * rmax), num=20):
        n_box = np.sum(radii <= box_size)
        n_boxes.append(n_box)
        box_sizes.append(box_size)
    #on fait une régression linéaire sur les points (log(box_size), log(n_boxes))
    log_box_sizes = np.log(box_sizes)
    log_n_boxes = np.log(n_boxes)
    coeffs = np.polyfit(log_box_sizes, log_n_boxes, 1)
    dimension_fractale = coeffs[0]
    return dimension_fractale

def plot(grid, radii):
    import matplotlib.pyplot as plt
    plt.imshow(grid.T, origin='lower')
    plt.title('Simulation de DLA')
    plt.show()
    plt.hist(radii[radii > 0], bins=30)
    plt.title('Distribution des rayons des particules')
    plt.xlabel('Rayon')
    plt.ylabel('Nombre de particules')
    plt.show()

if __name__ == "__main__":
    grid_size = 401
    n_particles = 10000
    grid, radii = simulator(grid_size, n_particles)
    dimension_fractale = dim_masse(radii)
    print('D box-counting :', dim_box(grid))
    print(f"Dimension fractale estimée: {dimension_fractale}")
    plot(grid, radii)

# dimension fractale par box-counting
def dim_box(grille):
    xs, ys = np.nonzero(grille)
    x0 = xs.min()
    y0 = ys.min()
    cote = max(xs.max() - x0, ys.max() - y0) + 1
    tailles = []
    n_boites = []
    s = 2
    while s <= cote / 4:
        boites = set()
        for i in range(len(xs)):
            bx = (xs[i] - x0) // s
            by = (ys[i] - y0) // s
            boites.add((bx, by))
        tailles.append(s)
        n_boites.append(len(boites))
        s = s * 2
    coeffs = np.polyfit(np.log(tailles), np.log(n_boites), 1)
    return -coeffs[0]
