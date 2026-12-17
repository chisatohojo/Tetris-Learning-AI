"""GA and neat-python populations plus standalone, masked inference models."""

from dataclasses import dataclass

import neat
import numpy as np
from neat.graphs import feed_forward_layers

from .phase21 import ROOT
from .q_collection import encode
from .q_equivalence import representative_mask


@dataclass
class Dense:
    layers: tuple

    @classmethod
    def create(cls, shape, rng):
        return cls(tuple((rng.normal(0, np.sqrt((2 if i < len(shape) - 2 else 1) / left), (right, left)).astype(np.float32),
                          rng.normal(0, .05, right).astype(np.float32))
                         for i, (left, right) in enumerate(zip(shape, shape[1:]))))

    def scores(self, values):
        for i, (weights, bias) in enumerate(self.layers):
            values = weights @ values + bias
            if i + 1 < len(self.layers):
                values = np.maximum(values, 0)
        return values


def breed(parent, partner, rng, settings):
    layers = []
    for left, right in zip(parent.layers, partner.layers):
        arrays = []
        for first, second in zip(left, right):
            child = np.where(rng.random(first.shape) < .5, first, second) if parent is not partner else first.copy()
            mutate = rng.random(child.shape) < settings["mutation_rate"]
            child[mutate] += rng.normal(0, settings["sigma"], mutate.sum()).astype(np.float32)
            arrays.append(child)
        layers.append(tuple(arrays))
    return Dense(tuple(layers))


def ga_next(population, scores, rng, settings):
    ranks = sorted(rng.permutation(len(population)), key=lambda i: scores[i], reverse=True)
    next_population = [population[i] for i in ranks[:round(settings["elite"] * len(population))]]

    def winner():
        draw = rng.choice(len(population), size=settings["tournament"], replace=False)
        return population[max(draw, key=lambda i: scores[i])]

    while len(next_population) < len(population):
        parent = winner()
        partner = winner() if rng.random() < settings["crossover_rate"] else parent
        next_population.append(breed(parent, partner, rng, settings))
    return next_population


class Score(float):
    """Keep arithmetic on episode scores, with a random rank for an exact tie."""

    def __new__(cls, value, tie):
        result = super().__new__(cls, value)
        result.tie = tie
        return result

    def __reduce__(self):
        return Score, (float(self), self.tie)

    def __eq__(self, other):
        return (float(self), self.tie) == (float(other), other.tie) if isinstance(other, Score) else super().__eq__(other)

    def __lt__(self, other):
        return (float(self), self.tie) < (float(other), other.tie) if isinstance(other, Score) else super().__lt__(other)

    def __gt__(self, other):
        return (float(self), self.tie) > (float(other), other.tie) if isinstance(other, Score) else super().__gt__(other)


def numeric_species_max(scores):
    """A new random rank on a tied score is not a species fitness improvement."""
    return max(map(float, scores))


@dataclass
class Sparse:
    layers: tuple
    outputs: np.ndarray
    size: int
    nodes: int
    connections: int

    @classmethod
    def create(cls, genome, config):
        keys = config.genome_config
        enabled = {gene.key: gene.weight for gene in genome.connections.values() if gene.enabled}
        layers, required = feed_forward_layers(keys.input_keys, keys.output_keys, enabled)
        index = {key: i for i, key in enumerate([*keys.input_keys, *sorted(required | set(keys.output_keys))])}
        incoming = {key: [] for layer in layers for key in layer}
        for (source, target), weight in enabled.items():
            if target in incoming and source in index:
                incoming[target].append((index[source], weight))
        all_layers = []
        for layer in layers:
            keys_in_layer = sorted(layer)
            genes = [genome.nodes[key] for key in keys_in_layer]
            if any(gene.activation != "tanh" or gene.aggregation != "sum" for gene in genes):
                raise ValueError("Unexpected NEAT phenotype functions")
            edges = [(i, source, weight) for i, key in enumerate(keys_in_layer) for source, weight in incoming[key]]
            all_layers.append((np.asarray([index[key] for key in keys_in_layer], dtype=np.intp),
                               np.asarray([e[0] for e in edges], dtype=np.intp),
                               np.asarray([e[1] for e in edges], dtype=np.intp),
                               np.asarray([e[2] for e in edges], dtype=np.float64),
                               np.asarray([gene.bias for gene in genes]), np.asarray([gene.response for gene in genes])))
        return cls(tuple(all_layers), np.asarray([index[k] for k in keys.output_keys]), len(index),
                   len(genome.nodes), len(genome.connections))

    def scores(self, inputs):
        values = np.zeros(self.size)
        values[:len(inputs)] = inputs
        for targets, dst, src, weights, bias, response in self.layers:
            aggregates = np.bincount(dst, weights=values[src] * weights, minlength=len(targets))
            values[targets] = np.tanh(np.clip(2.5 * (bias + response * aggregates), -60., 60.))
        return values[self.outputs]


def neat_population(settings, size, seed, source=ROOT / "configs/phase3-neat.ini"):
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, str(source))
    config.pop_size = size
    for name, value in settings.items():
        setattr(config.genome_config, name, value)
    population = neat.Population(config, seed=seed)
    population.reproduction.stagnation.species_fitness_func = numeric_species_max
    return population


def neat_next(population, scores, rng):
    for key, tie in zip(sorted(scores), rng.permutation(len(scores))):
        population.population[key].fitness = Score(scores[key], int(tie))
    keys = rng.permutation(tuple(population.species.species))
    population.species.species = {key: population.species.species[key] for key in keys}
    offspring = population.reproduction.reproduce(population.config, population.species,
                                                  population.config.pop_size, population.generation)
    if len(offspring) != population.config.pop_size:
        raise RuntimeError("NEAT failed to produce the fixed population size")
    population.population = offspring
    population.generation += 1
    population.species.speciate(population.config, offspring, population.generation)


def actor(model, observation, legal, _=None):
    mask = representative_mask(observation, legal)
    scores = model.scores(encode(observation).astype(np.float32) / 8)
    return int(np.where(mask, scores, -np.inf).argmax())
