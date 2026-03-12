import warnings
import time
import os
import glob
import itertools
import shutil

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from algorithms import pso
from algorithms import firefly

from data.dataset import load_and_preprocess_data
from models.mlp import create_model
from utils.io import save_results, compare_results
from utils.plots import merge_images


def main():
    # Listy parametrów testowych =============================================
    particle_counts = [10, 30] # ilość cząsteczek
    iteration_counts = [10, 50, 100] # maksymalna ilość iteracji
    test_sizes = [0.2, 0.8] # proporcja zbioru testowego do treningowego

    algorithms = [firefly, pso]
    for module in algorithms:
            algorithm_name = module.__name__.split('.')[-1].upper()
            dir_path = f"results/{algorithm_name}"
            if os.path.exists(dir_path):
                with open(f"{dir_path}/summary.txt", "w", encoding="utf-8") as f:
                    pass
    all_results = {}

    test_id = 0
    img_id = 1

    # Wszystkie kombinacje parametrów
    for n_particles, max_iter, test_size in itertools.product(
            particle_counts, iteration_counts, test_sizes):
        
        # Utworzenie danych i modelu =============================================
        X_train, X_test, y_train, y_test = load_and_preprocess_data(test_size)
        model = create_model(X_train.shape[1])

        # Uruchomienie algorytmów optymalizacji ==================================
        for module in algorithms:
            algorithm_name = module.__name__.split('.')[-1].upper()

            print(f"\n[TEST {test_id}] Uruchamianie {algorithm_name} | "
                  f"Cząsteczki: {n_particles}, Iteracje: {max_iter}, Test_size: {test_size}")
            
            start = time.time()
            result = module.run(model, X_train, y_train, X_test, y_test, n_particles, max_iter)
            duration = time.time() - start
            result['duration'] = duration

            # Zapis rezultatów =====================
            test_tag = f"P{n_particles}_I{max_iter}_T{int(test_size*100)}"
            save_results(result, algorithm_name.lower(), test_tag)
            all_results[f"{algorithm_name}_{test_tag}"] = result

            if (test_id % 11 == 0 or test_id % 11 == 1) and test_id > 1:
                temp_dir = f"results/{algorithm_name}/convergence/temp"
                pattern = os.path.join(temp_dir, "*.png")
                all_images = sorted(glob.glob(pattern), key=os.path.getmtime)
                last_6_images = all_images[-6:]
                if len(last_6_images) == 6:
                    merged_path = os.path.join(f"results/{algorithm_name}/convergence", f"convergence_{img_id}.png")
                    merge_images(last_6_images, merged_path, rows=2, cols=3)

                temp_dir = f"results/{algorithm_name}/prediction/temp"
                pattern = os.path.join(temp_dir, "*.png")
                all_images = sorted(glob.glob(pattern), key=os.path.getmtime)
                last_6_images = all_images[-6:]
                if len(last_6_images) == 6:
                    merged_path = os.path.join(f"results/{algorithm_name}/prediction", f"prediction_{img_id}.png")
                    merge_images(last_6_images, merged_path, rows=2, cols=3)
                
                if test_id % 11 == 1:
                    img_id += 1
                
            test_id += 1

    for module in algorithms:
        algorithm_name = module.__name__.split('.')[-1].upper()
        dir_path = f"results/{algorithm_name}/convergence/temp"
        shutil.rmtree(dir_path)
        dir_path = f"results/{algorithm_name}/prediction/temp"
        shutil.rmtree(dir_path)
    compare_results(all_results)

    print(f"\nProgram zakończył działanie")
        


if __name__ == "__main__":
    main()
