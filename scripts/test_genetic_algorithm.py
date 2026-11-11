
import torch

from src.nas.genetic_algorithm import (
    initialize_population,
    create_next_generation
)

from src.models.nas_cnn import NASCNN, validate_architecture


# Generate initial population
population = initialize_population(population_size=10)

print("Initial population:", len(population))


# Assign temporary fitness scores for testing only
fitnesses = [
    0.30, 0.45, 0.52, 0.38, 0.61,
    0.70, 0.42, 0.55, 0.48, 0.65
]

# Create next generation
next_population = create_next_generation(
    population=population,
    fitnesses=fitnesses,
    population_size=10,
    elite_size=2,
    mutation_rate=0.15
)

print("Next generation:", len(next_population))


# Verify every generated architecture
for i, config in enumerate(next_population):

    validate_architecture(config)

    model = NASCNN(config, num_classes=7)

    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (2, 7)

    print(
        f"Candidate {i+1}: "
        f"Blocks={config['num_blocks']}, "
        f"Parameters={sum(p.numel() for p in model.parameters())}"
    )


print("\nSUCCESS: Genetic Algorithm operations are working!")
