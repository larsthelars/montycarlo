from numpy.random import Generator
import numpy as np
from collections.abc import Callable, Sequence
from numpy.typing import ArrayLike, DTypeLike, NDArray
import matplotlib.pyplot as plt
from scipy.stats import poisson
from typing import Type

type InputSpec = DistributionMain | tuple[str, *tuple[float | Sequence[float], ...]]
type N1DArray[ScalarT: np.generic] = np.ndarray[tuple[int], np.dtype[ScalarT]]

gauss=lambda x,sig,mu: 1/np.sqrt(2*np.pi*sig**2) * np.exp(-(x-mu)**2/(2*sig**2))


class DistributionMain():
    """Parent class for the distribution classes. Contains a what() that prints the name of the distribution type, and the non __init__ methods for the distribution and custom errors for when they are called but not implemented.

    Raises:
        NotImplementedError: When a unimplemented method is called an error is raised containing the name of the distribution and the name of the method.
    """    
    
    #The colors used when ploting the distrebutions
    fillcolor="#0048ff43"
    edgecolor="#0048ffff"
    
    registry: dict[str,type["DistributionMain"]]={}
    def __init_subclass__(cls,) -> None:
        """Is run on when a new subclass is defined and automatically adds the name of the class to registry
        """        
        DistributionMain.registry[cls.__name__.lower()] = cls
    
    def  what(self)->None:
        """Prints the name of the distribution type
        Returns:
            distribution type (str) 
        """
        print(f"This is a {self.__class__.__name__.lower()} distribution.")
        
    def summarize(self)->tuple[float,float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float,float]: Tuple containing the initial variables.
        """
        raise NotImplementedError(f"summarize is not implemented for {self.__class__.__name__.lower()} distribution")
    
    def draw_samples(self,n:int,rng:Generator)->N1DArray[np.float64]:
        """Generates a dataset of size 'n' using the given numpy Generator.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        raise NotImplementedError(f"draw_samples is not implemented for {self.__class__.__name__.lower()} distribution")
    
    def plot(self)->None:
        """Plots the distribution
        """
        raise NotImplementedError(f"plot is not implemented for the {self.__class__.__name__.lower()} distribution")
class Constant(DistributionMain):
    """A distribution class for constant values, takes a float witch is always returned when a sample is drawn.
    
    Args:
        data (float): The constant value.
    """    
    def __init__(self,data:float)->None:
        self.data=data
        
    def summarize(self) -> tuple[float, float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float,float]: Tuple containing the constant value on the form Tuple[constant,0.0].
        """
        return self.data, 0.0
    
    def draw_samples(self,n:int,*args)->N1DArray[np.float64]:
        """Generates a dataset of size 'n', containing only the variable given on initialization.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return np.repeat(self.data,n)
        
    def plot(self)->None:
        d=self.data
        sig=0.01
        x=np.linspace(d-1,d+1,1000)
        plt.fill(x,gauss(x,sig,d),self.fillcolor)
        plt.plot(x,gauss(x,sig,d),)
        ax=plt.gca()
        ax.set_ylabel("Probability")
        ax.set_xlabel("Value")
        plt.show()
        plt.close()
class Normal(DistributionMain):    
    
    def __init__(self,mean,std)->None:
        self.mean=mean
        self.std=std
        
    def summarize(self)->tuple[float,float]:
        """Returns the variables given doing initialization of the class.

        Returns:
            tuple[float,float]:Tuple containing mean and standarddeviation in the form tuple[mean, std]
        """
        return self.mean,self.std
    
    def draw_samples(self, n: int, rng:Generator) -> N1DArray[np.float64]:
        """Generates a Gaussian dataset of size 'n' using rng.normal.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return rng.normal(self.mean,self.std,n)
    
    def plot(self) -> None:
        x=np.linspace(self.mean-3*(2+self.std),self.mean+3*(2+self.std),10000)
        plt.plot(x,gauss(x,self.std,self.mean),self.edgecolor)
        plt.fill(x,gauss(x,self.std,self.mean),self.fillcolor)
        ax=plt.gca()
        ax.set_ylabel("Probability")
        ax.set_xlabel("Value")
        plt.show()
        plt.close()

class Poisson(DistributionMain):
    
    def __init__(self,lam:float):
        self.lam=lam
        
    def summarize(self) -> tuple[float, float]:
        return self.lam, np.sqrt(self.lam)
    
    def draw_samples(self, n:int, rng:Generator) -> N1DArray[np.float64]:
        """Generates a poisson distribution dataset of size 'n' using rng.poisson.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return rng.poisson(self.lam,n).astype(float)
    
    def plot(self) -> None:
        x = np.arange(0, int(self.lam + 5 * np.sqrt(self.lam)) + 1)
        plt.bar(x,poisson.pmf(x,self.lam),color=self.fillcolor,edgecolor=self.edgecolor)
        ax=plt.gca()
        ax.set_ylabel("Probability")
        ax.set_xlabel("Events")
        plt.show()
        plt.close()

class Empirical(DistributionMain):
    
    def __init__(self,data:list[float]|N1DArray[np.float64]):
        self.data=np.asarray(data)
        
    def summarize(self) -> tuple[float, float]:
        return np.mean(self.data),np.std(self.data)
    
    def draw_samples(self, n: int, rng: Generator) -> N1DArray[np.float64]:
        """Generates a dataset of size 'n' using rng.choice.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            N1DArray[np.float64]: A 1 dimensional NDArray of dtype float64
        """
        return rng.choice(self.data,n)

    def plot(self) -> None:
        
        xtick,xcounts=np.unique(self.data,return_counts=True)

        plt.bar(xtick,xcounts,color=self.fillcolor,edgecolor=self.edgecolor)
        
        ax=plt.gca()
        ax.set_ylabel("Counts")
        ax.set_xlabel("Value")
        ax.set_xticks(xtick)
        ax.set_xticklabels(xtick)
        plt.grid(ls=":")
        
        plt.show()
        plt.close()


def propagate(function:Callable,input:list[InputSpec],samples:int=1000,rng:Generator|None=None)->Empirical:
    if rng==None:
        rng=np.random.default_rng(seed=123)
    
    
    def _build(spec)->DistributionMain:
        """Used to turn elements in the input list that isn't a distribution into a distribution
        Returns:
            DistributionMain: a newly initialized DistributionMain subclass or if one was given, the old one original one.
        """
        if isinstance(spec,DistributionMain):
            return spec
        name, *params = spec
        return DistributionMain.registry[name.lower()](*params)
    inputs=[_build(i) for i in input]

    numbers = [i.draw_samples(samples,rng) for i in inputs]
    
    return Empirical(function(*numbers))

x = Normal(1.0, 0.1)
y = ("Poisson",2.0)
z = Empirical([2.0, 1.9, 2.1, 2.0, 2.0, 1.8, 2.3])

def f(x, y, z):
    return (x+y) * z**2

w = propagate(f,[x, y, z])
w.plot()