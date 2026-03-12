import numpy as np

from sklearn.metrics import mean_squared_error
from models.mlp import apply_weights


class Particle:
    def __init__(self, dim):
        self.position = np.random.uniform(-1, 1, dim)
        self.velocity = np.zeros(dim)
        self.best_position = self.position.copy()
        self.score = float('inf')  # ocena fitness
        self.best_score = float('inf')  # najlepszy wynik lokalny


def pso_algorithm(fitness_func, dim, n_particles=30, max_iter=100, w=0.7, c1=1.5, c2=1.5):
    # Tworzymy listę cząstek jako Particle
    particles = [Particle(dim) for _ in range(n_particles)]

    # Znajdujemy najlepszą globalną cząstkę
    global_best = particles[0].position.copy()
    global_score = float('inf')
    history = []

    for _ in range(max_iter):
        for p in particles:
            # Oceniamy cząstkę
            p.score = fitness_func(p.position)

            # Aktualizuj najlepszą lokalną pozycję
            if p.score < p.best_score:
                p.best_score = p.score
                p.best_position = p.position.copy()

            # Aktualizuj najlepszą globalną pozycję
            if p.score < global_score:
                global_score = p.score
                global_best = p.position.copy()

        history.append(global_score)

        for p in particles:
            r1 = np.random.rand(dim)
            r2 = np.random.rand(dim)

            cognitive = c1 * r1 * (p.best_position - p.position)
            social = c2 * r2 * (global_best - p.position)
            p.velocity = w * p.velocity + cognitive + social
            p.position += p.velocity

    return global_best, history


def run(model, X_train, y_train, X_test, y_test, n_particles=30, max_iter=100):
    dim = sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)

    # Fitness function została zdefiniowana jako mean squared error (MSE)
    def fitness(position):
        temp_model = apply_weights(model, position.copy())
        pred = temp_model.predict(X_train)
        return mean_squared_error(y_train, pred)

    print(f"[INFO] Particle Swarm Optimization rozpoczyna działanie przez {max_iter} iteracji...")

    best_weights, history = pso_algorithm(
        fitness_func=fitness,
        dim=dim,
        n_particles=n_particles,
        max_iter=max_iter
    )

    # Test najlepszych znalezionych przez algorytm wag
    final_model = apply_weights(model, best_weights)
    y_pred = final_model.predict(X_test)

    metrics = {
        'mse': mean_squared_error(y_test, y_pred),
        'mae': np.mean(np.abs(y_test - y_pred)),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'r2': 1 - np.sum((y_test - y_pred)**2) / np.sum((y_test - np.mean(y_test))**2)
    }

    result = {
        'model': final_model,
        'history': history,
        'metrics': metrics,
        'predictions': y_pred,
        'y_true': y_test,
        'weights': best_weights,
        'particle_count': n_particles,
        'maks_iter': max_iter,
        'dimension': dim
    }

    return result
