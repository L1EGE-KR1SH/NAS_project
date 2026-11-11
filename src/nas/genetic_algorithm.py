
import copy
import random

from src.models.nas_cnn import (
    SEARCH_SPACE,
    sample_architecture,
    validate_architecture
)


# ==========================================
# 1. INITIALIZE POPULATION
# ==========================================

def initialize_population(population_size=10):

    population = []

    for _ in range(population_size):
        population.append(sample_architecture())

    return population


# ==========================================
# 2. TOURNAMENT SELECTION
# ==========================================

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


# ==========================================
# 3. CROSSOVER
# ==========================================

def crossover(parent1, parent2):

    # Choose the number of blocks from either parent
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

    # Inherit classifier properties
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


# ==========================================
# 4. MUTATION
# ==========================================

def mutate(architecture, mutation_rate=0.15):

    if not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1")

    child = copy.deepcopy(architecture)

    # Mutate number of blocks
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

    # Mutate individual block genes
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

    # Mutate classifier properties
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


# ==========================================
# 5. CREATE NEXT GENERATION
# ==========================================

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

    # Sort candidates by fitness
    ranked_indices = sorted(
        range(len(population)),
        key=lambda i: fitnesses[i],
        reverse=True
    )

    # Preserve best candidates
    new_population = [
        copy.deepcopy(population[i])
        for i in ranked_indices[:elite_size]
    ]

    # Generate remaining candidates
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
