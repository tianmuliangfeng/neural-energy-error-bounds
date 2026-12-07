# External MPFR integrator for the frozen energy functional

The external calculation uses the authors’ C++ implementation for smooth, two-dimensional tanh PDE examples, pinned at commit `4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a`. It uses directed 128-bit MPFR intervals, interval neural-network derivatives and rational cell sums. Its own examples integrate squared strong-form residuals. This adapter supplies the physical, signed energy functional of the frozen predictor. [Gründler, Maibaum and Petersen, original residual kernel](https://github.com/RubenDeAngelo/Function-Space-Bounds-for-NN/blob/4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a/Code/Function-Space-Bounds-for-NN/experiments/pde_revision_20261112/residual_kernel.cpp)

## Weights and interval arithmetic

Each integer or rational string denotes exactly the corresponding rational number. The Python bridge serializes weights in the authors’ row-by-row text layout. The upstream interval constructor converts each rational \(c\) to directed lower and upper MPFR endpoints. A non-dyadic rational generally has two different endpoints.

The source preparation step verifies the normalized upstream file hash and applies explicit substitutions in the coefficient loader and affine layer loop. The upstream exact-coefficient check becomes a finite-interval check. For \(v\in[l,h]\) and exact \(c\ge0\), choose \(v_-=l,v_+=h\). For \(c<0\), choose \(v_-=h,v_+=l\). Bound the product \(cv_-\) below using \(c_L\) if \(v_-\ge0\) and \(c_U\) otherwise. Bound \(cv_+\) above using \(c_U\) if \(v_+\ge0\) and \(c_L\) otherwise. Multiply and add with MPFR fused operations rounded down for the lower sum and up for the upper sum. Biases start the value sum in their enclosing intervals. Affine derivative sums start at zero. For a dyadic coefficient exactly representable at working precision these choices reduce to the authors’ scalar FMA.

The network value and both first derivatives use the upstream layer loop, tanh evaluations and interval product rule. Monotonic tanh gives its endpoint values and \(1-\tanh^2(z)\) encloses its derivative on the whole preactivation interval. Activations in both hidden layers share this rule. The adapter omits the accumulation of the unused second derivative components. No model parameters are retrained or quantized.

## Physical rectangle integrand

On either material strip let \(t=t_0+\sigma(x-x_0)\). Physical coordinates use \(\sigma=1,t_0=x_0\). Resistance coordinates use \(\sigma=1/(aR)\), \(R=\alpha+(1-\alpha)/\kappa\), and \(t_0=0\) on the left or \(t_0=\alpha/R\) on the right. Both ends of every cell are mapped with exact rationals before converting the resulting interval to MPFR. With \(n=N(t,y)\),

\[
v=B(t)B(y)n,\quad
v_x=\sigma B(y)\{B'(t)n+B(t)n_t\},\quad
v_y=B(t)\{B'(y)n+B(y)n_y\}.
\]

For \(B(z)=z(1-z)\) we compute the exact range on the coordinate interval from the endpoints and the stationary point \(z=1/2\) when contained. The range of \(B'=1-2z\) follows from its endpoints. For the reciprocal load, its cell range is exactly \([1/(1+x_h+y_h),1/(1+x_l+y_l)]\) before outward MPFR conversion. The load always uses physical \(x\). The constant load uses the singleton 1. Applying the authors’ directed square, product and sum operations to \(a(v_x^2+v_y^2)-2fv\) gives a signed range \([l,h]\) covering **every** position of the physical rectangle. A cell contributes its exact physical area times this range. The coordinate Jacobian is thereby accounted for in the area measure and \(\sigma\) in the derivative.

## Subdivision and enclosure

The initial two physical rectangles meet at the material interface, a set of zero area. Each has its own coefficient and one-sided coordinate slope. The implementation reuses the authors’ cell contribution type and deterministic max-gap ordering. As in the upstream loop it bisects both dimensions, intersects each child range with the parent range, multiplies by area, and replaces the parent contribution with the sum of the four children. Horizontal-then-vertical child order and increasing creation IDs break ties deterministically. Rational physical endpoints keep all descendants exact. The source modification removes the residual-specific assertion \(l\ge0\) and retains checks for nonempty ranges, positive areas and nested integral bounds.

If a parent range is \([L,H]\), then every child range \([l_i,h_i]\) satisfies \(L\le l_i\le h_i\le H\). With positive areas \(A_i\) and \(\sum_i A_i=A\), it follows that \(AL\le\sum_i A_i l_i\le\sum_i A_i h_i\le AH\), including when \(L<0\). All pairwise intersections, area products and global sums use GMP rationals. Thus the difference of the rational global endpoints bounds the integral uncertainty without a sampling assumption.

## Counts and time

Each box evaluation propagates a **whole rectangle** through the network once. There are zero point quadrature evaluations. After \(k\) completed four-way splits there are \(2+3k\) live leaves and \(2+4k\) box evaluations, counting the roots and discarded parents. The recorded row is the first completed partition satisfying each target. A budget-limited row preserves the final valid enclosure. The solver checks time between atomic splits and may complete the split in progress when time expires. The outer duration runs from loading the frozen JSON through receipt of the individual native checkpoint and includes rational serialization and process startup. The native duration starts after model parsing and the clock handshake and includes both root evaluations and refinement.

For an exact endpoint replay of a budget-limited row, use the saved leaf count as the cap, a target smaller than the saved width, and sufficient wall time. Replaying a target-reached row uses the same target and cap. Compilation and toolchain installation are one-time setup costs shared across cases.
