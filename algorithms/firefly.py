import numpy as np

from sklearn.metrics import mean_squared_error
from models.mlp import apply_weights


class Particle:
    def __init__(self, dim):
        self.position = np.random.uniform(-1, 1, dim)
        self.score = float('inf')  # jasność / ocena fitness


def firefly_algorithm(fitness_func, dim, n_fireflies=30, max_iter=100, alpha=0.3, beta0=1.0, gamma=0.1):
    # Tworzymy listę świetlików jako Particle
    fireflies = [Particle(dim) for _ in range(n_fireflies)]
    
    # Oceniamy początkowe jasności (fitness)
    for f in fireflies:
        f.score = fitness_func(f.position)
    
    # Znajdujemy najlepszy świetlik
    best_firefly = min(fireflies, key=lambda f: f.score)
    best_score = best_firefly.score
    history = [best_score]

    for _ in range(max_iter):
        for i in range(n_fireflies):
            for j in range(n_fireflies):
                if fireflies[j].score < fireflies[i].score:

                    # Oblicz odległość między świetlikami
                    r = np.linalg.norm(fireflies[i].position - fireflies[j].position)
                    beta = beta0 * np.exp(-gamma * r ** 2)

                    # Aktualizuj pozycję świetlika i dodaj losowy ruch
                    step = beta * (fireflies[j].position - fireflies[i].position) + alpha * (np.random.rand(dim) - 0.5)
                    fireflies[i].position += step

                    # Oceń nową pozycję
                    fireflies[i].score = fitness_func(fireflies[i].position)

                    # Aktualizuj najlepszego świetlika
                    if fireflies[i].score < best_score:
                        best_score = fireflies[i].score
                        best_firefly = Particle(dim)
                        best_firefly.position = fireflies[i].position.copy()
                        best_firefly.score = best_score

        history.append(best_score)

    return best_firefly.position, history


def run(model, X_train, y_train, X_test, y_test, n_fireflies=30, max_iter=100):
    dim = sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)

    # Fitness function została zdefiniowana jako mean squared error (MSE)
    def fitness(position):
        temp_model = apply_weights(model, position.copy())
        pred = temp_model.predict(X_train)
        return mean_squared_error(y_train, pred)

    print(f"[INFO] Firefly Algorithm rozpoczyna działanie przez {max_iter} iteracji...")

    best_weights, history = firefly_algorithm(
        fitness_func=fitness,
        dim=dim,
        n_fireflies=n_fireflies,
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
        'particle_count': n_fireflies,
        'maks_iter': max_iter,
        'dimension': dim
    }

    return result
