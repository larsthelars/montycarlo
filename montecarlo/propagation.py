from matplotlib.pylab import Generator
import numpy as np
from collections.abc import Callable
from numpy.typing import ArrayLike, DTypeLike, NDArray
import matplotlib.pyplot as plt
from scipy.stats import poisson



type N1DArray[ScalarT: np.generic] = np.ndarray[tuple[int], np.dtype[ScalarT]]

gauss=lambda x,sig,mu: 1/np.sqrt(2*np.pi*sig**2) * np.exp(-(x-mu)**2/(2*sig**2))


class DistrebutionMain():
    
    def  what(self)->None:
        """Returns the name of the distrebution type
        Returns:
            distrebution type (str) 
        """
        print(f"This is a {self.__class__.__name__.lower()} distrebution.")
        
    def summarize(self)->tuple[float,float]:
        """Returns the mena and standartdiviation.

        Returns:
            tuple[float,float]: mean and standartdiviation in the form tuple[mena, standartdiviation]
        """        
        raise NotImplementedError(f"summarize is not implementet for {self.__class__.__name__.lower()} distrebution")
    
    def draw_sampels(self,n:int,rng:np.random.Generator)->N1DArray[np.float64]:
        """Generates a dataset of size 'n' using the given numpy Generator.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            ndarray1dFlaot: _description_
        """
        raise NotImplementedError(f"draw_sampels is not implementet for {self.__class__.__name__.lower()} distrebution")
    
    def plot(self)->None:
        """plots the distrebution
        """
        raise NotImplementedError(f"plot is not implementet for the {self.__class__.__name__.lower()} distrebution")
class Constant(DistrebutionMain):
    
    def __init__(self,data:float)->None:
        self.data=data
        
    def draw_sampels(self,n:int,*args)->N1DArray[np.float64]:
        
        return np.repeat(self.data,n)
        
    def summarize(self) -> tuple[float, float]:
        return self.data, 0.
    
    def plot(self)->None:
        d=self.data
        sig=0.01
        x=np.linspace(d-1,d+1,1000)
        plt.fill(x,gauss(x,sig,d),"#0048ff43")
        plt.plot(x,gauss(x,sig,d),"#0048ffff")
        ax=plt.gca()
        ax.set_ylabel("Chanes")
        ax.set_xlabel("Data value")
        plt.show()
        plt.close()
class Normal(DistrebutionMain):    
    
    def __init__(self,mean,std)->None:
        self.mean=mean
        self.std=std
        
    def summarize(self)->tuple[float,float]:
        return self.mean,self.std
    
    def draw_sampels(self, n: int, rng: Generator) -> N1DArray[np.float64]:
        return rng.normal(self.mean,self.std,n)
    
    def plot(self) -> None:
        x=np.linspace(self.mean-3*(2+self.std),self.mean+3*(2+self.std),10000)
        plt.plot(x,gauss(x,self.std,self.mean),"#0048ffff")
        plt.fill(x,gauss(x,self.std,self.mean),"#0048ff43")
        ax=plt.gca()
        ax.set_ylabel("Chanes")
        ax.set_xlabel("Data value")
        plt.show()
        plt.close()

class Poisson(DistrebutionMain):
    
    def __init__(self,lam:float):
        self.lam=lam
        
    def summarize(self) -> tuple[float, float]:
        return self.lam, np.sqrt(self.lam)
    
    def draw_sampels(self, n:int, rng: Generator) -> N1DArray[np.float64]:  
        return rng.poisson(self.lam,n) # type: ignore
    
    def plot(self) -> None:
        x = np.arange(0, int(self.lam + 5 * np.sqrt(self.lam)) + 1)
        print(x)
        plt.bar(x,poisson.pmf(x,self.lam),color="#0048ff43",edgecolor="#0048ffff")
        ax=plt.gca()
        ax.set_ylabel("Chanes")
        ax.set_xlabel("Data value")
        plt.show()
        plt.close()
        

    
class Empirical(DistrebutionMain):
    
    def __init__(self,data:list[float]|N1DArray[np.float64]):
        self.data=np.asarray(data)
        
    def summarize(self) -> tuple[float, float]:
        return np.mean(self.data),np.std(self.data)
    
    def draw_sampels(self, n: int, rng: Generator) -> N1DArray[np.float64]:
        return rng.choice(self.data,n)

    def plot(self) -> None:
        
        xtick,xcounts=np.unique(self.data,return_counts=True)

        plt.bar(xtick,xcounts,color="#0048ff43",edgecolor="#0048ffff")
        
        ax=plt.gca()
        ax.set_ylabel("Chanes")
        ax.set_xlabel("Data value")
        ax.set_xticks(xtick)
        ax.set_xticklabels(xtick)
        plt.grid(ls=":")
        
        plt.show()
        plt.close()
        
def propagate(function:Callable,):
    ...
