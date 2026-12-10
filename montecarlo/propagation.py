import numpy as np
from collections.abc import Callable
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt
from IPython.display import HTML, display

type ndarray1dFlaot=np.ndarray[tuple[int],np.dtype[np.float64]]


class DistrebutionMain():
    mean:float=1
    sigma:float=1
    data:ArrayLike=np.array([])
    
    def __init__(self,mean:float,sigma:float) -> None:
        self.mean=mean
        self.sigma=sigma
    def  distrebution_tyep(self)->str:
        """Returns the name of the distrebution type
        Returns:
            distrebution type (str) 
        """
        return "This is a "+str(__name__).lower()+"distrebution."
        
    def summarize(self)->tuple[float,float]:
        """Returns the mena and standartdiviation.

        Returns:
            tuple[float,float]: mean and standartdiviation in the form tuple[mena, standartdiviation]
        """        
        raise NotImplementedError("summarize is not implementet for this distrebution")
    
    def draw_sampels(self,n:int,rng:np.random.Generator)->ndarray1dFlaot:
        """Generates a dataset of size 'n' using the given numpy Generator.

        Args:
            n (int): The number of draws made to generate the data set, ae. the size of the data set.
            rng (Generator): The numpy.random.Generator used to simulate the data set.

        Returns:
            ndarray1dFlaot: _description_
        """
        raise NotImplementedError("draw_sampels is not implementet for this distrebution")
    def plot(self)->None:
        """plots the distrebution
        """
        raise NotImplementedError("plot is not implementet for this distrebution")
class Constant(DistrebutionMain):
# I am litrely lying
#
#    def __init__(self,mean:float,sigma:float=0)->None:
#        """Only difrent betwean Constant.__init__ and Distrebution_main.__init__ is that sigma defaults to 0, it is unused, the user may therfor choes not to give one.
#        The sigma value is only presned so as to keap the number of input varibels the same betwean the distrebution and therby avoid anoying edgcasses that may hapen when looping over multipel distrebutions.
#        Args:
#            mean (float): _description_
#            sigma (float, optional): _description_. Defaults to 0.
#        """
#        self.mean=mean

    def __init__(self,data:ArrayLike|float)->None:
        if type(data)==ArrayLike:
            self.data=data
            self.dataIsArrayLiek=True
        elif type(data)==float:
            self.n=data
            self.dataIsArrayLiek=False
        
    def draw_sampels(self,n:int,*args)->ndarray1dFlaot:
        if self.dataIsArrayLiek:
            return np.array(self.data)
        else:
            return np.ones(shape=(n))*self.n
        
    def plot(self,display_method:str="show",**kwargs)->None:

        fig=plt.plot(self.data,kwargs=kwargs)
        
        match display_method:
            case "show":
                plt.show()
            case "HTML":
                display(HTML(fig))
            case _:
                raise ValueError(f"{display_method} is a unknown display_method")
                
                
                
        
        
class Normal(DistrebutionMain):
        
        
    def summarize(self)->tuple[float,float]:
        ...

class Poisson(DistrebutionMain):
    ...
class Empirical(DistrebutionMain):
    ...

def propagate(function:Callable,):
    ...
    