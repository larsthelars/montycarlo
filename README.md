# A Python Package for Ease-of-use Uncertainty Propagation

Named montycarlo after monte carlo propagation and monty python like literally everything else in Python.

MontyCarlo is fundementely a library for monte carlo uncertainty propagation.

## Installation
Clone this repository. Navigate to the folder on your machine, activate the environment for which you want the package installed and execute:
```bash
pip install -e .
```
The package is now available for this environment.


## Content

propagate() A function that does uncertainty propagation using monte carlo simulation

distributions() A function that, when called, prints the distributions implemented for propagate (DistributionMain subclasses)

A parent class, DistributionMain(), whose subclasses are what can be propagated

## Your owen distribution

To add your owen distribution type for propagate() you make a subclass of DistributionMain().

For propagate() to be abel to use your custom distribution it must contain a draw_samples() that takes a int (number of draws) and a np.random.Generator, and returns a 1 dimensional np array.

Giving it a __init__() is technically not necessary, but is needed to give the distribution custom values doing initialization.

## Example


