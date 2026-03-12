import os
import pandas as pd

from utils.plots import plot_comparisons, plot_convergence, plot_predictions

# Zapis wyników ==============================================================================================
def save_results(results, algorithm_name, test_tag):

    print(f"[SAVE] Zapisywanie wyników dla {algorithm_name}_{test_tag}...")

    output_dir_name = f"results/{algorithm_name}"
    os.makedirs(output_dir_name, exist_ok=True)

    # Zakomentowane - określimy czy potrzebne przy pisaniu sprawozdania
    # Wyniki modelu ==================================
    #np.savetxt(os.path.join(output_dir_name, f"y_test_{test_tag}.csv"), results['y_true'], delimiter=",")
    #np.savetxt(os.path.join(output_dir_name, f"y_pred_{test_tag}.csv"), results['predictions'], delimiter=",")

    # Historia optymalizacji ==================================
    #pd.DataFrame(results['history'], columns=["MSE"]).to_csv(
    #    os.path.join(output_dir_name, f"score_history_{test_tag}.csv"), index_label="iteration")

    # Najlepsze wagi ================================== 
    #if 'weights' in results:
    #    np.savetxt(os.path.join(output_dir_name, f"best_weights_{test_tag}.csv"), results['weights'], delimiter=",")


    # Podsumowanie przebiegu ==================================
    summary_text = f"""
    ==============================
    PODSUMOWANIE {test_tag}
    ==============================

    Wykorzystany algorytm:          {algorithm_name}
    Liczba cząsteczek:              {results['particle_count']}
    Wymiar przestrzeni poszukiwań:  {results['dimension']}

    ------------------------------
    Metryki jakości modelu:
    ------------------------------
    - Najlepszy MSE (trening):      {results['metrics']['mse']:.6f}
    - Najlepszy MAE:                {results['metrics']['mae']:.6f}
    - Najlepszy RMSE:               {results['metrics']['rmse']:.6f}
    - Najlepszy R2:                 {results['metrics']['r2']:.6f}

    


    """

    with open(os.path.join(output_dir_name, "summary.txt"), "a", encoding="utf-8") as f:
        f.write(summary_text)

    plot_predictions(results, algorithm_name, test_tag)
    plot_convergence(results['history'], algorithm_name, test_tag)


def compare_results(results):
    print(f"\n[SAVE] Porównywanie wszytkich wyników...")

    os.makedirs("results/compare", exist_ok=True)

    records = []
    for key, res in results.items():
        parts = key.split('_')
        algo = parts[0]
        p = int(parts[1][1:])
        i = int(parts[2][1:])
        t = int(parts[3][1:]) / 100.0

        records.append({
            'Algorytm': algo,
            'Ilość cząsteczek': p,
            'Ilość iteracji': i,
            'Zbiór testowy': t,
            'MSE': res['metrics']['mse'],
            'Czas': res.get('duration', 0)
        })

    transformed_results = pd.DataFrame(records)

    plot_comparisons(transformed_results)


    
    


