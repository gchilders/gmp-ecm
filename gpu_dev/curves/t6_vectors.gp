\\ t6_vectors.gp -- reference values of the -param 4 curves mod N for
\\ gpu_dev/edw_curve_test (vectors), written to the file VEC (default
\\ t6.vec in the current directory):  gp -q t6_vectors.gp
\\ Composite N (the bench inputs): k = 2..60 in Q, then reduced; prime N
\\ (60..300 digits, and small ones): k = 2..40 and 40 random 32-bit k, over
\\ F_p from the theorem's fractional model.
read("t6_check.gp");
if (type(VEC) != "t_STR", VEC = "t6.vec");
system(Str("rm -f ", VEC));
B = "../bench/";
Ns = vector(7, i, eval(readstr(Str(B, "c", [60,100,155,200,250,270,300][i]))[1]));
t6_vectors(VEC, Ns, vector(59, i, i + 1));
setrand(20261130);
{Ps = concat([nextprime(10^59), nextprime(10^99), nextprime(2^511), nextprime(10^199),
             nextprime(10^299), 10007, 1000003], vector(3, i, randomprime([2^200, 2^201])));}
ks = concat(vector(39, i, i + 1), vector(40, i, 2 + random(2^32 - 2)));
t6_vectors(VEC, Ps, ks);
print("vectors in ", VEC);
