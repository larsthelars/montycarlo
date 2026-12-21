# A Python Package for Ease-of-use Uncertainty Propagation

## This package contains:

    propagate() A function that does uncertainty propagation using monte carlo simulation

    distributions() A function that, when called, prints the distributions implemented for propagate (DistributionMain subclasses)

    A parent class, DistributionMain(), whose subclasses are what can be propagated

## Making your owen distribution

    To add your owen distribution type for propagate() you make a subclass of DistributionMain().
    For propagate() to be abel to use your custom distribution it must contain a draw_samples() that takes a int (number of draws) and a np.random.Generator, and returns a 1 dimensional np array.
    Giving it a __init__() is technically not necessary, but is needed to give the distribution custom values doing initialization.


This package was made for DatF.