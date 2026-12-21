from numpy.random import Generator
import numpy as np
from collections.abc import Callable, Sequence
import matplotlib.pyplot as plt
from scipy.stats import poisson

type N1DArray[ScalarT: np.generic] = np.ndarray[tuple[int], np.dtype[ScalarT]]
type InputSpec = DistributionMain | tuple[str, *tuple[float | N1DArray[np.float64] | Sequence[float], ...]]

gauss=lambda x, sig, mu: 1 / np.sqrt(2 * np.pi * sig**2) * np.exp(-(x - mu)**2 / (2 * sig**2))


class DistributionMain():
    """Parent class for the distribution classes. Contains a what() that prints the name of the distribution type, and the non __init__ methods for the distribution and custom errors for when they are called but not implemented.

    Raises:
        NotImplementedError: When a unimplemented method is called an error is raised containing the name of the distribution and the name of the method.
    """    
    
    #The colors used when plotting the distributions
    fillcolor="#0048ff43"
    edgecolor="#0048ffff"
    
    registry: dict[str, type["DistributionMain"]] = {}
    def __init_subclass__(cls,) -> None:
        """Is run on when a new subclass is defined and automatically adds the name of the class to registry
        """        
        DistributionMain.registry[cls.__name__.lower()] = cls
    
    def  what(self) -> None:
        """Prints the name of the distribution type
        """
        print(f"This is a {self.__class__.__name__.lower()} distribution.")
        
    def summarize(self) -> tuple[float, float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float, float]: Tuple containing the initial variables.
        """
        raise NotImplementedError(f"summarize is not implemented for {self.__class__.__name__.lower()} distribution")
    
    def draw_samples(self, n:int, rng:Generator) -> N1DArray[np.float64]:
        """Generates a dataset of size 'n' using the given numpy Generator.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        raise NotImplementedError(f"draw_samples is not implemented for {self.__class__.__name__.lower()} distribution")
    
    def plot(self) -> None:
        """Plots the distribution
        """
        raise NotImplementedError(f"plot is not implemented for the {self.__class__.__name__.lower()} distribution")
    
    def data(self) -> None:
        """Returns the data
        """
        raise NotImplementedError(f"data is not implemented for the {self.__class__.__name__.lower()} distribution")
class Constant(DistributionMain):
    """A distribution class for constant values, takes a float witch is always returned when a sample is drawn.
    
    Args:
        constant (float): The constant value.
    """    
    def __init__(self, constant:float) -> None:
        self.cons=constant
        
    def summarize(self) -> tuple[float, float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float, float]: Tuple containing the constant value on the form Tuple[constant,0.0].
        """
        return self.cons, 0.0
    
    def draw_samples(self, n:int, *args) -> N1DArray[np.float64]:
        """Generates a dataset of size 'n', containing only the variable given on initialization.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return np.repeat(self.cons, n)
        
    def plot(self) -> None:
        """Plots the constant value using plt.bar. Why would you plot a constant value tho?
        """
        xtick, xcounts=np.unique(self.cons, return_counts=True)
        
        plt.bar(xtick, xcounts, color = self.fillcolor, edgecolor = self.edgecolor)
        ax=plt.gca()
        ax.set_ylabel("Probability")
        ax.set_xlabel("Value")
        plt.show()
        plt.close()
class Normal(DistributionMain):    
    """A distribution class for Gaussian values, takes a mean value and value for the standart deviation.
    
    Args:
        mean (float): The mean value of the gaussian distribution.
        std (float): The standart deviation of the gaussian distribution.
    """ 
    def __init__(self, mean:float, std:float) -> None:
        self.mean=mean
        self.std=std
        
    def summarize(self) -> tuple[float, float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float,float]:Tuple containing mean and standarddeviation in the form tuple[mean, std]
        """
        return self.mean, self.std
    
    def draw_samples(self, n: int, rng:Generator) -> N1DArray[np.float64]:
        """Generates a Gaussian dataset of size 'n' using rng.normal.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return rng.normal(self.mean, self.std, n)
    
    def plot(self) -> None:
        """Plots the gaussian distribution.
        """        
        
        x=np.linspace(self.mean-3 * (self.std), self.mean+3 * (self.std), 10000)
        
        plt.plot(x, gauss(x, self.std, self.mean), self.edgecolor)
        plt.fill(x, gauss(x, self.std, self.mean), self.fillcolor)
        ax=plt.gca()
        ax.set_ylabel("Probability")
        ax.set_xlabel("Value")
        plt.show()
        plt.close()

class Poisson(DistributionMain):
    """A distribution class for possion values, takes expected rate of occurrences.
    
    Args:
        lam (float): The expected rate of occurrences.
    """
    def __init__(self, lam:float) -> None:   
        self.lam=lam
        
    def summarize(self) -> tuple[float, float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float, float]: Tuple containing the expected rate of occurrences and the deviation in the form tuple[expected rate, deviation]
        """        
        return self.lam, np.sqrt(self.lam)
    
    def draw_samples(self, n:int, rng:Generator) -> N1DArray[np.float64]:
        """Generates a poisson distribution dataset of size 'n' using rng.poisson.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return rng.poisson(self.lam, n).astype(float)
    
    def plot(self) -> None:
        """Plots the possion distribution using plt.bar.
        """        
        x = np.arange(0, int(self.lam + 5 * np.sqrt(self.lam)) + 1)
        
        plt.bar(x, poisson.pmf(x, self.lam), color=self.fillcolor, edgecolor=self.edgecolor)
        ax=plt.gca()
        ax.set_ylabel("Probability")
        ax.set_xlabel("Events")
        plt.show()
        plt.close()

class Empirical(DistributionMain):
    """A distribution class for Empirical values, takes a list or array like of floats.
    
    Args:
        data (list[float] | N1DArray[np.float64]): A  list of floats or a 1 dimensional arraylike with the dtype of np.float64.
    """  
    def __init__(self, dataset: list[float] | N1DArray[np.float64]):      
        self.dataset=np.asarray(dataset)
        
    def summarize(self) -> tuple[float, float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float, float]: Tuple containing the mean and the std of the data in the form tuple[mean, std]
        """        
        return np.mean(self.dataset), np.std(self.dataset)
    
    def draw_samples(self, n: int, rng: Generator) -> N1DArray[np.float64]:
        """Generates a dataset of size 'n' using rng.choice.

        Args:
            n (int): The number of draws made to generate the dataset, ae. the size of the dataset.
            rng (Generator): The numpy.random.Generator used to simulate the dataset.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return rng.choice(self.dataset, n)

    def plot(self) -> None:
        """Plots a histogram of the data.
        """        
        plt.hist(self.dataset,histtype="step",color=self.edgecolor,density=True)
        plt.hist(self.dataset,histtype="stepfilled",color=self.fillcolor,density=True)
        ax=plt.gca()
        ax.set_ylabel("Probability")
        ax.set_xlabel("Value")
        plt.grid(ls=":")
        
        plt.show()
        plt.close()

    def data(self) -> N1DArray[np.float64]:
        """Returns the dataset in the

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDarray of dtype float64 containing the empiric data 
        """        
        return self.dataset

class Uniform(DistributionMain):
    """A distribution class for Uniform distributions, takes a min and then max value.
    
    Args:
        min (float): The lover boundary of the distribution.
        max (float): The higher boundary of the distribution.
    """ 
    def __init__(self, min:float, max:float) -> None:       
        self.min=min
        self.max=max

    def summarize(self) -> tuple[float, float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float, float]: Tuple containing the lover bound and the hight bound of the distribution in the form tuple[min, max]
        """         
        return (self.min, self.max)

    def draw_samples(self, n: int, rng: Generator) -> N1DArray[np.float64]:
        """Generates a dataset of size 'n' using rng.uniform.

        Args:
            n (int): The number of draws made to generate the dataset, ae. the size of the dataset.
            rng (Generator): The numpy.random.Generator used to simulate the dataset.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return rng.uniform(self.min, self.max, n)
    
    
    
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