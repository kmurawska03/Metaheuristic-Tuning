import os
import seaborn as sns
from PIL import Image
import matplotlib.pyplot as plt

# Generacja wykresów =========================================================================================
def plot_predictions(results, algorithm_name, test_tag):
    plt.figure(figsize=(6, 6))
    plt.scatter(results['y_true'], results['predictions'], alpha=0.6, edgecolors='k')
    plt.plot([min(results['y_true']), max(results['y_true'])],
             [min(results['y_true']), max(results['y_true'])], 'r--', label='Idealna zgodność')
    plt.xlabel('Wartość rzeczywista')
    plt.ylabel('Wartość przewidywana')
    plt.title(f'Porównanie wartości testu {test_tag}')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_dir_name = f"results/{algorithm_name}/prediction/temp"
    os.makedirs(output_dir_name, exist_ok=True)
    plt.savefig(f"{output_dir_name}/{test_tag}.png")
    plt.close()

def plot_convergence(history, algorithm_name, test_tag):
    plt.figure(figsize=(6, 4))
    plt.plot(history, color='blue', linewidth=2)
    plt.xlabel('Iteracja')
    plt.ylabel('Błąd MSE')
    plt.title(f'Zbieżność algorytmu testu {test_tag}')
    plt.grid(True)
    plt.tight_layout()

    output_dir_name = f"results/{algorithm_name}/convergence/temp"
    os.makedirs(output_dir_name, exist_ok=True)
    plt.savefig(f"{output_dir_name}/{test_tag}.png")
    plt.close()

def plot_comparisons(results):
    sns.set(style="whitegrid")
    for param in ["Ilość cząsteczek", "Ilość iteracji", "Zbiór testowy"]:
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=results, x=param, y="MSE", hue="Algorytm", marker="o")
        plt.title(f"MSE w zależności od parametru: {param}")
        plt.tight_layout()
        plt.savefig(f"results/compare/mse_vs_{param.lower().replace(' ', '_')}.png")
        plt.close()

        plt.figure(figsize=(10, 6))
        sns.lineplot(data=results, x=param, y="Czas", hue="Algorytm", marker="o")
        plt.title(f"Czas w zależności od parametru: {param}")
        plt.tight_layout()
        plt.savefig(f"results/compare/time_vs_{param.lower().replace(' ', '_')}.png")
        plt.close()


        from PIL import Image

# Łączenie wykresów =========================================================================================
def merge_images(image_paths, output_path, rows=2, cols=3, padding=10, bg_color=(255,255,255)):
    images = [Image.open(p) for p in image_paths]
    width, height = images[0].size

    total_width = cols * width + (cols - 1) * padding
    total_height = rows * height + (rows - 1) * padding

    merged_img = Image.new('RGB', (total_width, total_height), bg_color)

    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        x = col * (width + padding)
        y = row * (height + padding)
        merged_img.paste(img, (x, y))

    merged_img.save(output_path)