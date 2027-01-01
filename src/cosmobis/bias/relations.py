"""Relations between bias parameters, as {name: function of the parameters}."""

# Co-evolution (local Lagrangian bias): tidal and third-order non-local biases from b1
coevolution = {"bs2": lambda p: -4.0 / 7.0 * (p["b1"] - 1.0),
               "b3nl": lambda p: p["b1"] - 1.0}
