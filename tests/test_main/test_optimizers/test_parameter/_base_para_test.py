"""Base helper for optimizer parameter initialization tests."""

# Author: Simon Blanke
# Email: simon.blanke@yahoo.com
# License: MIT License

import numpy as np

search_space = {"x1": np.arange(-100, 101, 1)}


def _base_para_test_func(opt_para, optimizer):
    """Verify that optimizer __init__ stores the given parameter attribute."""
    opt = optimizer(search_space, initialize={"vertices": 1}, **opt_para)

    para_key = list(opt_para.keys())[0]
    para_value = getattr(opt, para_key)

    if para_key == "acquisition_function":
        assert para_value == opt_para[para_key]
    else:
        assert para_value is opt_para[para_key]
