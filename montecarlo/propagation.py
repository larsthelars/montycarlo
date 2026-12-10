import numpy as np
from collections.abc import Callable

type ndarray1dFlaot=np.ndarray[tuple[int],np.dtype[np.float64]]


class Distrebution_main():
        
    def  distrebution_tyep(self)->str:
        """Returns the name of the distrebution type
        Returns:
            distrebution type (str) 
        """
        raise NotImplementedError("distrebution_tyep is not implementet for this distrebution")
        
    def summarize(self)->tuple[float,float]:
        """Returns the mena and standartdiviation.

        Returns:
            tuple[float,float]: mena and standartdiviation in the form tuple[mena, standartdiviation]
        """        
        raise NotImplementedError("summarize is not implementet for this distrebution")
    
    def draw_sampels(self,n:int,rng:np.random.Generator)->ndarray1dFlaot:
        """_summary_

        Args:
            n (int): _description_
            rng (Generator): _description_

        Returns:
            ndarray1dFlaot: _description_
        """
        raise NotImplementedError("draw_sampels is not implementet for this distrebution")
    def plot(self):
        """plots the distrebution
        """
        raise NotImplementedError("plot is not implementet for this distrebution")
class Constant(Distrebution_main):
    ...

class Normal(Distrebution_main):
    ...

class Poisson(Distrebution_main):
    ...
class Empirical(Distrebution_main):
    ...

def propagate(function:Callable,):
    ...
    