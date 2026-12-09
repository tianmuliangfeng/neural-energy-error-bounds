Localized trace bounds for the 35 disputed comparisons

Run the following command from the manuscript directory, with Python 3.10
or later and assertions enabled.

    python anc/spike-bound/check_traces.py

The check reads the frozen weights from anc/abc-replication.zip. It uses
the 35 pairs marked "disagrees" at the tightest width in the archived
ranking study. In four pairs the physical seed-five field on P3 had the
smaller certified functional. In the other 31 the physical seed-three
field on P4 had the larger functional.

The lower bounds use horizontal temperature differences. Choose a strip
[x0,x1] within the right material and divide [y0,y1] into intervals I.
Let J_I bound below |v(x1,y)-v(x0,y)| for every y in I. Cauchy--Schwarz
on each horizontal segment gives the energy lower bound

    integral a |grad v|^2 >= kappa/(x1-x0) sum_I |I| J_I^2.

The readout before multiplication by x(1-x)y(1-y) has absolute value at
most B = |b3| + sum_j |w3_j|. Both loads satisfy 0 <= f <= 1, and the
boundary factor integrates to 1/36. Subtracting B/18 from the displayed
bound gives a lower bound for F_f(v) on the entire square.

The trace evaluator propagates rational intervals through the exact
stored affine layers and uses monotonicity of tanh. To enclose exp(-2|z|),
it halves the argument until it lies in [0,1/2], uses alternating Taylor
sums of degrees 11 and 12, and squares the bounds back with outward
rounding to multiples of 2^-48. For |z| >= 24 it uses
1-tanh(|z|) <= 2 exp(-2|z|) <= 2^-47. The temperature jump is bounded
below by the distance between the two trace intervals. The construction
uses neither network derivatives nor the original validated integrator.

All four P3 comparisons use [0.361,0.367] x [0.30,0.70] with 80 equal
y intervals. The lower bounds on F_f, rounded down, are

    P3_physical_seed0               13.52
    P3_physical_noise0.001_rep0      13.49
    P3_physical_noise0.001_rep1      13.39
    P3_physical_noise0.01_rep0       11.30

For P4_physical_seed3 the rectangle is [0.4752082,0.4752101] x
[0.48,0.52] with 16 equal y intervals. The lower bound, rounded down,
is 673.41. The P3 seed-five upper endpoint is less than 6.443 and all
31 P4 opponents have negative upper endpoints. These opposing endpoints
come from the original strict integration records. The program compares
the exact rationals before rounding any values for display.

comparisons.csv lists every pair, the hashes of both frozen weight files,
the new trace lower bound and the smallest recorded upper endpoint for
the opposing field. The greatest opposing upper endpoint on P3 is
7605670659186110617985/1180591620717411303424. On P4 it is
-66444117324509339/36893488147419103232, for P4_resistance_checkpoint1.
The default command rechecks the CSV against the archive. Pass
--write-table to regenerate it.
