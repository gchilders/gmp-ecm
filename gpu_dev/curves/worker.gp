\\ worker.gp -- group orders for (family, prime) pairs.
\\ env: CLASS = "b<bits>" (random prime of that many bits; part A) or
\\              "d<digits>" (prime uniform in [c/sqrt2, c*sqrt2], c = 10^(d-0.5);
\\              part B), J0, J1 (sample range [J0, J1)), FAMSET = "A" (all
\\              16 families) or "B" (the 13 main ones), OUT (output file).
\\ Sample j uses its own seed, so one prime p_j serves every family and the
\\ data do not depend on how [J0, J1) is split between workers.
\\ Output lines (tab separated):
\\   p  j  p_j
\\   F  j  v2 v3 v5 v7 v11 v13  q1:e1,q2:e2,..  C
\\ with q the primes 17 <= q <= 2^20 dividing #E (exponent e), and C the
\\ cofactor of #E built from primes > 2^20: 1, the prime itself, or -1 if
\\ composite (then ECM with B1 <= 2^20 cannot succeed).
default(parisizemax, 2^30);
read("families.gp");
CLASS = getenv("CLASS"); J0 = eval(getenv("J0")); J1 = eval(getenv("J1"));
OUT = getenv("OUT");
FL = if (getenv("FAMSET") == "A", concat(FAMS, FAMS_A_EXTRA), FAMS);
CV = Vecsmall(CLASS); kind = Strchr(CV[1]); sz = eval(Strchr(CV[2..#CV]));
code = if (kind == "b", 1000 + sz, 2000 + sz);
LIM = 2^20;
SMALL = [2, 3, 5, 7, 11, 13];
fails = 0;
{
for (j = J0, J1 - 1,
  setrand(code * 10^9 + j);
  my(p, buf = List());
  if (kind == "b", p = nextprime(2^(sz - 1) + random(2^(sz - 1))),
    my(c = 10.^(sz - 0.5), lo = floor(c / sqrt(2)), hi = floor(c * sqrt(2)));
    p = nextprime(lo + random(hi - lo)));
  listput(buf, Str("p\t", j, "\t", p));
  foreach (FL, f,
    my(fun = famfun(f), N = 0, tries = 0);
    while (!N && tries < 20, tries++;
      iferr (my(c = fun(p, famk(f)), E = ellinit(c, p)); if (E != [], N = ellcard(E)),
        err, fails++));
    if (!N, error(Str("no curve for ", f, " at p = ", p)));
    my(M = factor(N, LIM), v = vector(#SMALL), mid = List(), C = 1);
    for (i = 1, #M~, my(q = M[i, 1], e = M[i, 2]);
      if (q <= 13, v[primepi(q)] = e,
        if (q <= LIM && isprime(q), listput(mid, Str(q, ":", e)), C *= q^e)));
    C = if (C == 1, 1, if (isprime(C), C, -1));
    listput(buf, Str(f, "\t", j, "\t", strjoin(apply(x -> Str(x), v), "\t"), "\t",
                     if (#mid, strjoin(Vec(mid), ","), "-"), "\t", C)));
  write(OUT, strjoin(Vec(buf), "\n")));
write(OUT ".done", Str("fails\t", fails));
}
quit;
