from numpy.random import Generator
import numpy as np
from collections.abc import Callable
from montecarlo.distributions import DistributionMain, Empirical
from montecarlo.typing import InputSpec


def propagate(function:Callable, input:list[InputSpec], samples:int=1000, rng:Generator | None = None) -> Empirical:
    """Monte Carlo propagates errors of given distributions over a given function.

    Args:
        function (Callable): The function that is being propagated, receives one array per input in order. The function must be compatible with numpy arrays.
        
        input (list[InputSpec]): A list of inputs, they are inserted into the function in order.
        The list may contain any combination of DistributionMain and tuple's containing the name of a distribution followed by a list of the inputs variables.
        For example is Empirical([2.0, 1.9, 2.1, 2.0, 2.0, 1.8, 2.3]) equivalent with ("Empirical",[2.0, 1.9, 2.1, 2.0, 2.0, 1.8, 2.3]). The string is NOT case sensitive.
        
        samples (int, optional): The number of samples drawn. Defaults to 1000.
        
        rng (Generator | None, optional): The np.random.Generator used when drawing samples, np.random.default_rng(seed=123) is used when None. Defaults to None.

    Returns:
        Empirical: The propagated distribution in the form of a Empirical, the dataset can get pulled by using .data().
    """    
    if rng is None:
        rng=np.random.default_rng(seed=123)
    
    def _build(spec) -> DistributionMain:
        """Used to turn elements in the input list that isn't a distribution into a distribution
        Returns:
            DistributionMain: a newly initialized DistributionMain subclass or if one was given, the old one original one.
        """
        if isinstance(spec, DistributionMain):
            return spec
        name, *params = spec
        try:
            cls=DistributionMain.registry[name.lower()]
        except KeyError:
            raise ValueError(f"Unknown distribution '{name}'. Available: {list(DistributionMain.registry)}")
        return cls(*params)
    inputs=[_build(i) for i in input]

    numbers = [i.draw_samples(samples,rng) for i in inputs]
    
    return Empirical(function(*numbers))

def distributions(do_doc:bool=True):
    """Prints the names of all distribution subclasses. 

    Args:
        do_doc (bool, optional): Wether or not to print docstring. Defaults to True.
    """    
    if do_doc:
        for sub in DistributionMain.registry:
            print(str(sub)+"\n"+str(sub.__doc__)+"\n\n")
    else:
        for sub in DistributionMain.registry:
            print(str(sub))