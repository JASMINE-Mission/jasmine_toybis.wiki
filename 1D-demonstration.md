The 1D demonstration notebook (demonstration.ipynb) looks for the optimal solution via iteration of each of the following three blocks in sequence: source parameters (S, in this case, right ascension, proper motion in right ascension and parallax), attitude (E for exposure, in this case, the telescope pointing in right ascension and scaling of the image on the projected focal plane) and the calibration (C, in this case, just three parameters: $c_0 + c_1 \eta_{i}(t) + \frac{c_2}{2}\eta_{i}(t)^2$). 

Each block is solved by finding the solution to the equation $D \Delta p = (o-c)$, where D is the design matrix and contains the derivatives of the model with respect to the parameters, $p$, $\Delta p$ is the update in the parameters necessary to move towards the optimal, $o$ are the observations at all epochs, and $c$ are the predicted observations at each epoch in pixel coordinates (full forward modelling). 

The parameters $p$ can either be the true values of a source ($\alpha$, $\mu_\alpha$ and $\varpi$), the attitude at one epoch, or the calibration parameters (assumed timed independent). We solve for $\Delta p$ for each star separately (all epochs). In the same way, we solve for $\Delta p$ for each exposure separately (all sources) (_Note that a single pointing could correspond to several epochs, but in this example, one epoch <=> one pointing <=> one exposure_). This demonstration explores the effects of changing the other in the sequence in which we optimize each block: either C->E->S or C->S->E.

Each time we solve for $\Delta p$ we do the following:
1. Build $D$ by computing the derivatives of the model with respect to the parameters. For that, we use [automatic differentiation with jax.](https://jax.readthedocs.io/en/latest/automatic-differentiation.html)
2. Normalize: $N = D^T D$ and $b = D^T(o - c)$. This makes the design matrix square so that we can invert it.
3. Solve for $\Delta p$ via [Cholesky factorization of $N$](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cho_solve.html)

**NOTES**
- The functions are mapped either along the sources axis (fixed epoch) or along the epochs axis (one source). That also applies to the derivatives. The gradient function has to be mapped. However, because the calibrations are constant in time, the mapping along the calibration axis has to be done twice: for all sources and for all epochs. _Can this strategy be scaled up to time-dependent calibrations?_
- The Design matrix shape changes depending on the block being optimized. 
> * If optimizing the attitude, $D$ has as many rows as sources and as many columns as parameters in the attitude (two in this case).
> * If optimizing the source parameters, $D$ has as many rows as epochs the source has been observed and as many columns as parameters we are solving for in the source (three in this case).
> * If optimizing the calibration, $D$ has as many rows as the sum of the of number of sources times the number of observations per source, and as many columns as parameters in the calibration (three in this case).
- The normalized matrix, on the other hand, will always be a square matrix the size of the parameters being fitted. In the case of the source parameters of one source, in this example, this is a 3x3 matrix. In the case of the attitude parameters of one exposure, in this example, this is a 2x2 matrix. 