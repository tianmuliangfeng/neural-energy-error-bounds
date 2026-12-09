Independent integration of the disputed pairwise comparisons

These calculations use the 37 frozen weight files involved in the 35 opposite
diagnostic signs at the requested width 1/10000. They read the ranking records
and weights directly from ../abc-replication.zip. The numerical code imports
neither the validated integrator nor the original floating diagnostic. The new
evaluations use physical coordinates and forward differentiation of the two
tanh layers and boundary factors. The signed functional is the integrated
conductivity-weighted squared gradient minus twice the physical load term.

Run these commands in this directory with Python 3 and NumPy (tested with
NumPy 2.3.5). A single BLAS thread is sufficient. Both scripts also accept
--archive PATH and --output DIRECTORY. Give both the same output directory.

    python check_signs.py
    python resolve_layers.py

The first script reads the disputed pairs from the original result table.
It verifies each weight hash against the manifest and both original receipts,
checks the PDE and coordinate labels, and reconstructs the exact signed
difference interval for every pair. For each of the 37 distinct networks it
uses tensor-product eight-point Gauss quadrature on 4, 8, 16, 32, 64 and 128
uniform panels per axis per material. The two coarsest grids reproduce the
original floating diagnostic within the tolerances in the script.

The second script revisits the five P3 fields and the P4 physical seed-three
field. At each y node it partitions the horizontal line on each material near
the first-layer transitions. It brackets sign changes of each second-layer
preactivation, bisects them, and adds nodes on both sides at distances scaled
by the local slope. It integrates the resulting subintervals at Gauss orders
8, 10 and 12, using respectively 16, 32 and 64 uniform y panels and increasing
the initial x resolution. All six estimates lie in their archived intervals
at each setting. With the finest split calculation for these six fields and
the largest uniform grid for the other 31, all 37 estimates lie in the exact
archived intervals and all 35 pairwise signs agree. These checks have no
validated quadrature remainder.

integrals.csv records all uniform estimates, their energy and load components,
the position and value of the largest sampled gradient density, the weight
hashes and the exact intersection of the original strict intervals. In
pairs.csv each difference is the named field a minus b. split-integrals.csv
gives the same energy and load components for the three line-split settings.
resolved-pairs.csv reports the final comparisons. midline-peaks.csv measures
the strongest sampled gradient-density peak on the line y=1/2. Its width is
the distance between the two neighboring crossings of half its sampled
height. The final column measures the horizontal distance from the peak to
the nearest eight-panel Gauss abscissa on its material.

For P4 physical seed three, the original eight-panel estimate is -0.175588.
Even 128 uniform panels per axis give -0.145247. The finest split estimate is
15030.15737535, comprising gradient energy 15030.51033399 minus a load term
of 0.35295864. At y=1/2 the density peaks near x=0.47520915 with half-height
width about 0.0000007303. The nearest original fine-grid abscissa is about
0.003896 away. For P3 the eight-panel rule samples quite close to the seed-five
peak and gives 27.0140, while the split rule gives 6.4422. For its four
comparators, the eight-panel estimates are 2.5180 to 5.6593 and the split
estimates are 50.0673 to 51.2009. The uniform 16-panel rule already recovers
the four P3 orderings. The 31 P4 signs remain opposite on every uniform grid
through 128 panels per axis.
