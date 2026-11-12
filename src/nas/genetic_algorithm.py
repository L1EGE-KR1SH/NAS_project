
import copy
import random

from src.models.nas_cnn import (
    SEARCH_SPACE,
    sample_architecture,
    validate_architecture
)

def initialize_population(population_size=10):

    population = []

    for _ in range(population_size):
        population.append(sample_architecture())

    return population

def tournament_selection(population, fitnesses, tournament_size=3):

    if len(population) != len(fitnesses):
        raise ValueError("Population and fitness sizes must match")

    if not population:
        raise ValueError("Population cannot be empty")

    if not 1 <= tournament_size <= len(population):
        raise ValueError("Invalid tournament size")

    candidates = random.sample(
        range(len(population)),
        tournament_size
    )

    winner = max(candidates, key=lambda i: fitnesses[i])

    return copy.deepcopy(population[winner])

def crossover(parent1, parent2):    
    num_blocks = random.choice([
        parent1["num_blocks"],
        parent2["num_blocks"]
    ])

    child = {
        "num_blocks": num_blocks,
        "filters": [],
        "kernel_sizes": [],
        "activations": [],
        "pooling": []
    }

    gene_keys = [
        "filters",
        "kernel_sizes",
        "activations",
        "pooling"
    ]

    for key in gene_keys:

        for i in range(num_blocks):

            available = []

            if i < len(parent1[key]):
                available.append(parent1[key][i])

            if i < len(parent2[key]):
                available.append(parent2[key][i])

            child[key].append(random.choice(available))

    
    child["dropout"] = random.choice([
        parent1["dropout"],
        parent2["dropout"]
    ])

    child["fc_units"] = random.choice([
        parent1["fc_units"],
        parent2["fc_units"]
    ])

    validate_architecture(child)

    return child






def mutate(architecture, mutation_rate=0.15):

    if not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1")

    child = copy.deepcopy(architecture)

    
    if random.random() < mutation_rate:

        child["num_blocks"] = random.choice(
            SEARCH_SPACE["num_blocks"]
        )

        new_blocks = child["num_blocks"]

        for key in [
            "filters",
            "kernel_sizes",
            "activations",
            "pooling"
        ]:

            while len(child[key]) < new_blocks:
                child[key].append(
                    random.choice(SEARCH_SPACE[key])
                )

            child[key] = child[key][:new_blocks]

    
    for key in [
        "filters",
        "kernel_sizes",
        "activations",
        "pooling"
    ]:

        for i in range(child["num_blocks"]):

            if random.random() < mutation_rate:
                child[key][i] = random.choice(
                    SEARCH_SPACE[key]
                )

    
    if random.random() < mutation_rate:
        child["dropout"] = random.choice(
            SEARCH_SPACE["dropout"]
        )

    if random.random() < mutation_rate:
        child["fc_units"] = random.choice(
            SEARCH_SPACE["fc_units"]
        )

    validate_architecture(child)

    return child






def create_next_generation(
    population,
    fitnesses,
    population_size=10,
    elite_size=2,
    mutation_rate=0.15
):

    if len(population) != len(fitnesses) or not population:
        raise ValueError("Invalid population or fitness values")

    if not 1 <= elite_size <= population_size:
        raise ValueError("Invalid elite size")

    if any(score is None for score in fitnesses):
        raise ValueError("All candidates must have fitness scores")

    
    ranked_indices = sorted(
        range(len(population)),
        key=lambda i: fitnesses[i],
        reverse=True
    )

    
    new_population = [
        copy.deepcopy(population[i])
        for i in ranked_indices[:elite_size]
    ]

    
    while len(new_population) < population_size:

        parent1 = tournament_selection(
            population, fitnesses
        )

        parent2 = tournament_selection(
            population, fitnesses
        )

        child = crossover(parent1, parent2)

        child = mutate(child, mutation_rate)

        new_population.append(child)

    return new_population
