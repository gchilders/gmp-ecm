\\ check.gp -- sanity checks of families.gp (run by run.sh; output in
\\ results/check.txt).
\\  1. GMP-ECM params 0-3: Montgomery A and x0 mod N against the values
\\     "ecm -v -v -param P -sigma S" printed (file given in env ECMREF:
\\     lines "P S A x0").
\\  2. Rational torsion: elltors of each family's curve over Q for small k.
\\  3. Mod p: each family's order is divisible by its claimed constant, and
\\     the torsion points exist (#E(F_p)[n] via the full torsion of the
\\     reduced curve: ellgroup structure contains the claimed group).
default(parisizemax, 2^30);
read("families.gp");
ref = getenv("ECMREF");
{if (ref, my(L = readvec(ref), bad = 0);
  for (i = 1, #L, my(P = L[i][1], S = L[i][2], N = L[i][3], A = L[i][4], X = L[i][5],
      r = eval(Str("A_P", P))(N, S));
    if (lift(r[1]) != A || lift(r[2]) != X, bad++; print("MISMATCH param ", P, " sigma ", S),
      print("param ", P, " sigma ", S, ": A and x0 equal to ecm -v output")));
  if (bad, error("param mismatch")));}

ks = [2, 3, 5];
gks = [[5,3], [7,2], [9,2]];
{
foreach (concat(FAMS, FAMS_A_EXTRA), f,
  my(res = List(), fun = famfun(f));
  for (i = 1, 3, my(k = if (f == "S11", [ks[i], i % 2],
        if (setsearch(Set(["T2x4h","T2x4q","T2x4r","T2x4e"]), f), gks[i],
          if (f == "P0", ks[i] + 5, ks[i]))));
    my(E = ellinit(fun(0, k)), T = elltors(E)[2]);
    listput(res, T);
    if (T != mapget(TORS, f), error(Str("torsion ", f, " k=", k, ": ", T))));
  print(f, ": rational torsion ", Vec(res), " (claimed ", mapget(TORS, f), ") OK"));
}
\\ mod p: divisibility and group structure over many primes
{
setrand(12345);
foreach (concat(FAMS, FAMS_A_EXTRA), f,
  my(fun = famfun(f), n = 0, m = mapget(DIV, f), T = mapget(TORS, f), bad = 0, i = 0);
  while (n < 300, i++;
    my(p = nextprime(2^40 + random(2^40)), k = famk(f), c, E, G);
    iferr (c = fun(p, k); E = ellinit(c, p); if (E == [], error("sing")), err, next);
    G = ellgroup(E);
    n++;
    if (ellcard(E) % m, bad++);
    \\ claimed torsion T = [t1(,t2)] must embed: t1 | G[1], and t2 | G[2]
    if (G[1] % T[1] || (#T > 1 && (#G < 2 || G[2] % T[2])), bad++));
  print(f, ": ", n, " random 41-bit primes, ", m, " | #E and ", T, " <= E(F_p) in ",
        n - bad, "/", n));
}
\\ special members named in the sources
{
my(E = auxE(0, [0,-1,0,-120,432]), Q = elladd(E, [-6,30], [-12,0]));
print("S11: P + P2 = ", Q, " -> sigma = ", 120/(Q[1] - 24) + 5, " (BBBKM: sigma = 11)");
E = auxE(0, [0,0,0,-5,0]); Q = ellmul(E, [-1,2], 2);
print("S94: 2P = ", Q, " -> sigma = ", Q[1], " (BBBKM: sigma = 9/4)");
for (k = 2, 4, my(Q = ellmul(auxE(0, [0,0,0,-36,0]), [-3,9], k), t = (Q[1] + 6)/(Q[1] - 6),
    e = 3*(t^2 - 1)/(8*t));
  print("T2x4g2 k=", k, ": e = ", e, " issquare: ", issquare(e)));
}
