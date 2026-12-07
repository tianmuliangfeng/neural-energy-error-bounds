# A rigorous enclosure of the physical network functional

[How to run these commands](../../README.md#run-the-supplementary-commands) · [Original archived text](original-text/integration_proof.txt)

The integral benchmark takes a frozen network, a vertical interface at \(0<\alpha<1\), right conductivity \(\kappa>0\), and a source \(f=1\) or \(f=(1+x+y)^{-1}\). Both codes integrate

\[
F_f(v)=\int_{(0,1)^2} a(v_x^2+v_y^2)-2fv .
\]

Every weight, bias, geometric parameter and target width is read as an exact rational. Let \(B(t)=t(1-t)\) and \(W(t,y)=B(t)B(y)N(t,y)\). For physical coordinates \(x=t\). For resistance coordinates set \(R=\alpha+(1-\alpha)/\kappa\). The inverse map is \(x_L(t)=Rt\) or \(x_R(t)=\alpha+\kappa(Rt-\alpha)\). The split is at \(t_\alpha=\alpha/R\). Thus within either material patch the density in \((t,y)\) is

\[
g=c_x W_t^2+c_y W_y^2-2j f(x(t),y)W,\qquad
(c_x,c_y,j)=
\begin{cases}(a,a,1)&t=x,\\(1/R,a^2R,aR)&t=s(x).\end{cases}
\]

These exact coefficients incorporate the area element and the derivative with respect to the physical \(x\). Both methods split before integration, so neither evaluates a derivative across the jump in conductivity.

## Remainder for the reciprocal source

On \(K=[t_0,t_1]\times[y_0,y_1]\), let \(d=1+x(t_0)+y_0>0\). The slope \(\lambda=dx/dt\) is positive on each material. With one normalized coordinate \(\xi\in[0,1]\) varying and the other fixed, the source has the form \(1/(d_*+h\xi)\), where \(d_*\ge d\) and \(h=\lambda(t_1-t_0)\) or \(h=y_1-y_0\). At every point of the closed panel,

\[
\left|\frac{1}{m!}\partial_\xi^m f\right|
=\frac{h^m}{(d_*+h\xi)^{m+1}}
\le \frac{h^m}{d^{m+1}},\qquad 0\le m\le12 .
\]

The integer \(\lceil 2^{70}h^m/d^{m+1}\rceil\) is therefore a valid coefficient majorant on the whole panel. At quadrature nodes the exact rational \(1/(1+x(t)+y)\) is rounded outwards directly. The constant source instead has zeroth coefficient one and higher coefficients zero. No polynomial load projection is used for this comparison. The original PDE study used projected loads and a separate error bound on the solution in the energy norm. [Source-specific adapter](../code/ours.py) · [Original PDE load correction](../../completion/code/completion_load.py)

## Network derivatives, roundoff and tensor integration

In a normalized direction, sums of absolute Taylor coefficients bound affine combinations and convolutions bound products. With \(T=\tanh Z\) and \(S=1-T^2\), \(T'=Z'S\) and the identity for \(S\) propagate the coefficients through both layers. Intervals for each activation on the whole box tighten its initial \(S\) bound. The network derivatives in both physical input directions use \(S\,\partial_i Z\), so the same univariate recursions also enclose the mixed derivatives required when differentiating each gradient component further in a chosen direction. Multiplication by the bubble factors, the material coefficients and the source supplies upper bounds \(M_{i,m}\) on \(|\partial_{\xi_i}^m g|/m!\) for \(m=1,12\). Dyadic products and divisions used for these bounds round upwards. [Directional coefficient recurrences](../../phase6/code/phase6_jets.py) · [Density assembly](../../completion/code/completion_quadrature.py)

Let \(t_i\) be six rational nodes snapped to a \(2^{-40}\) grid. Let \(\ell_i\) be their Lagrange polynomials. Integrating the Hermite interpolant at these actual nodes gives value weights \(A_i=\int_0^1(1-2\ell_i'(t_i)(z-t_i))\ell_i(z)^2\,dz\), derivative weights \(b_i=\int_0^1(z-t_i)\ell_i(z)^2\,dz\), and \(H=\int_0^1\prod_i(z-t_i)^2\,dz\). The code computes these constants exactly and checks that the \(A_i\) are positive and sum to one. Hermite's interpolation remainder and the omitted derivative samples yield a one-dimensional radius \((\sum_i|b_i|)M_{i,1}+H M_{i,12}\), where \(i\) in \(M_{i,m}\) denotes the direction. Expanding \(I_x I_y-Q_x Q_y=(I_x-Q_x)I_y+Q_x(I_y-Q_y)\) and using positivity gives a panel radius

\[
r_K=|K|\sum_{i=1}^2\left[(\textstyle\sum_j|b_j|)M_{i,1}+H M_{i,12}\right].
\]

At each of the 36 tensor nodes the dyadic field calculation bounds parameter quantization, activation evaluation, both gradient components, coefficients and products. Each directed weighted panel sum is an interval \(Q_K\). Summing \(Q_K+[-r_K,r_K]\) gives the rigorous global enclosure. With scaled ideal magnitudes \(a,c\), center errors \(p,q\), and scale \(S=2^{70}\), a truncated multiplication has center error at most \(1+\lceil(aq+cp+pq)/S\rceil\) integer units. Activation evaluation checks its outward point enclosure and propagates input error using the Lipschitz constant one. [Full node proof](../../completion/docs/completion_integration.md) · [Implementation](../../completion/code/completion_quadrature.py)

## Stopping and counters

The driver initializes both material panels. It bisects the panel with the largest truncation bound along the direction with the larger contribution. The global enclosure width is the sum of its nonnegative node-interval width and \(2\sum_Kr_K\). If the latter exceeds the next target, that mesh cannot attain it. This lower bound on the **reported width** permits postponing point evaluation until a target is attainable. The first eligible mesh receives actual point intervals and an endpoint check. The same mesh may meet several widths. On timeout the driver returns the last complete enclosure and the total work including any partially evaluated mesh. The certificate's leaf count and timestamp record the mesh on which those endpoints were established.

Each evaluated analytic rectangle counts once as a box; each evaluated pair of physical quadrature coordinates counts once as a point regardless of the number of scalar network quantities returned there. Cache hits do not add samples. Evaluating children after discarding a parent still counts all actual work. One completed panel uses 36 point evaluations. On a full binary mesh grown from the two material roots, \(L\) active leaves require \(2L-2\) analytic box evaluations. These work units have different costs from an interval evaluator that encloses an entire rectangle in one call. [Counters and time checks](../code/ours.py) · [Frozen measurement rules](../protocols/protocol.json)

## Independent analytic checks

Four manufactured weight files make the complete field \(B(t)B(y)\). In the homogeneous constant-source case \(F=1/45-1/18=-1/30\). For a heterogeneous constant source, exact polynomial moments give \(F\) on both patches. For a heterogeneous reciprocal source the independent check integrates the degree-24 Chebyshev projection by rational polynomial moments, includes the residual bound \(1/(8|T_{25}(-2)|)\) on either side of the functional and checks containment of this entire reference interval. This follows from \(\|B(t)B(y)\|_\infty\le1/16\), area one and the factor of two multiplying the load. Both coordinate systems pass this reciprocal check. All checks also verify the actual point and box counts. [Executable four-case check](../code/check_ours.py)
