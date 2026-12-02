import numpy as np
from main import (
    step1_bisection,
    step2_reference,
    step3_sweep,
    step4_plots,
)

r_c = step1_bisection()
ref_data, res_fopt = step2_reference(r_c)
res = step3_sweep(r_c, ref_data, res_fopt)
step4_plots(res, ref_data, res_fopt)