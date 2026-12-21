import numpy as np
from collections.abc import Sequence
from montycarlo.distributions import DistributionMain

type N1DArray[ScalarT: np.generic] = np.ndarray[tuple[int], np.dtype[ScalarT]]
type InputSpec = DistributionMain | tuple[str, *tuple[float | N1DArray[np.float64] | Sequence[float], ...]]