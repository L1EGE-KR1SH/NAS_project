
import os
import sys
import json
import csv
import random
from pathlib import Path

import numpy as np
import torch

from src.nas.genetic_algorithm import (
    initialize_population,
    create_next_generation
)

from src.nas.fitness import evaluate_fitness
from src.models.nas_cnn import NASCNN


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

POPULATION_SIZE = 10
GENERATIONS = 3
ELITE_SIZE = 2
MUTATION_RATE = 0.15

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "nas"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = OUTPUT_DIR / "search_history.csv"
BEST_FILE = OUTPUT_DIR / "best_architecture.json"


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", torch.cuda.get_device_name(0)
      if torch.cuda.is_available() else "CPU")


# --------------------------------------------------
# ARCHITECTURE CACHE
# --------------------------------------------------

fitness_cache = {}


def architecture_key(architecture):
    return json.dumps(architecture, sort_keys=True)


# --------------------------------------------------
# FITNESS EVALUATION
# --------------------------------------------------

def get_fitness(architecture):

    key = architecture_key(architecture)

    if key in fitness_cache:
        print("Architecture already evaluated. Using cached fitness.")
        return fitness_cache[key]

    # Give each architecture a reproducible initialization.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    fitness = evaluate_fitness(architecture)

    fitness_cache[key] = fitness

    return fitness


# --------------------------------------------------
# SAVE SEARCH HISTORY
# --------------------------------------------------

def save_history(history):

    with open(HISTORY_FILE, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "generation",
                "candidate",
                "fitness",
                "parameters",
                "architecture"
            ]
        )

        writer.writeheader()
        writer.writerows(history)


# --------------------------------------------------
# MAIN NAS SEARCH
# --------------------------------------------------

def run_nas():

    print("\nStarting Neural Architecture Search")

    population = initialize_population(
        population_size=POPULATION_SIZE
    )

    history = []

    best_fitness = -1
    best_architecture = None

    # ----------------------------------------------
    # GENERATION LOOP
    # ----------------------------------------------

    for generation in range(GENERATIONS):

        print("\n" + "=" * 55)
        print(f"GENERATION {generation + 1}/{GENERATIONS}")
        print("=" * 55)

        fitnesses = []

        # ------------------------------------------
        # EVALUATE POPULATION
        # ------------------------------------------

        for index, architecture in enumerate(population):

            print(
                f"\nCandidate {index + 1}/{POPULATION_SIZE}"
            )

            fitness = get_fitness(architecture)

            fitnesses.append(fitness)

            model = NASCNN(architecture)

            parameters = sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )

            del model

            print(f"Fitness: {fitness:.4f}")
            print(f"Parameters: {parameters:,}")

            history.append({
                "generation": generation + 1,
                "candidate": index + 1,
                "fitness": fitness,
                "parameters": parameters,
                "architecture": architecture_key(architecture)
            })

            save_history(history)

            # Update global best
            if fitness > best_fitness:

                best_fitness = fitness
                best_architecture = architecture.copy()

                with open(BEST_FILE, "w") as file:

                    json.dump(
                        {
                            "fitness": best_fitness,
                            "generation": generation + 1,
                            "architecture": best_architecture
                        },
                        file,
                        indent=4
                    )

                print("NEW BEST ARCHITECTURE SAVED!")

        # ------------------------------------------
        # GENERATION SUMMARY
        # ------------------------------------------

        print("\nGeneration Summary")

        print(
            f"Best fitness: {max(fitnesses):.4f}"
        )

        print(
            f"Average fitness: "
            f"{sum(fitnesses) / len(fitnesses):.4f}"
        )

        print(
            f"Overall best fitness: {best_fitness:.4f}"
        )

        # ------------------------------------------
        # CREATE NEXT GENERATION
        # ------------------------------------------

        if generation < GENERATIONS - 1:

            population = create_next_generation(
                population=population,
                fitnesses=fitnesses,
                population_size=POPULATION_SIZE,
                elite_size=ELITE_SIZE,
                mutation_rate=MUTATION_RATE
            )

    # --------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("NAS SEARCH COMPLETED")
    print("=" * 55)

    print(f"Best validation macro F1: {best_fitness:.4f}")

    print("\nBest architecture:")
    print(json.dumps(best_architecture, indent=4))

    print("\nResults saved to:")
    print(HISTORY_FILE)
    print(BEST_FILE)


if __name__ == "__main__":
    run_nas()
