\\ gen_two.gp: new two-factor cases (author's set after the review), in the
\\ reviewer's case format "kind par sigma B1 N A x0 p1 q1 p2 q2".
\\ Run: gp -q ../r3_eds_cpu_review/gen.gp gen_two.gp > two_cases.txt
\\ Each case: two primes p1, p2 with a curve (Suyama sigma, chosen separately
\\ mod p1 and mod p2, combined by CRT) whose stage-1 order is a prime <= B2max
\\ modulo each; N = p1 p2 c (two3) and N = p1 p2 (two2).  B2max varies so
\\ that the automatic D ranges from 2310 to 510510.
setrand(20261202);
emit(kind, par, s, B1, N, A, x0, ps, qs) =
{
  my(t = Str(kind, " ", par, " ", s, " ", B1, " ", N, " ", A, " ", x0));
  for (i = 1, #ps, t = Str(t, " ", ps[i], " ", qs[i]));
  print(t);
}
two(d1, d2, B1, B2max) =
{
  my(p1 = randomprime([10^(d1-1), 10^d1]), p2 = randomprime([10^(d2-1), 10^d2]),
     c = randomprime([10^39, 10^40]), r1, r2, N, a1, a2, A, X);
  r1 = findcurve(p1, B1, B2max, 1, 0, 0); r2 = findcurve(p2, B1, B2max, 1, 0, 0);
  if (r1 == 0 || r2 == 0, return(0));
  a1 = suyama(r1[1], p1); a2 = suyama(r2[1], p2);
  N = p1 * p2 * c;
  A = lift(chinese([Mod(a1[1], p1), Mod(a2[1], p2), Mod(random(c), c)]));
  X = lift(chinese([Mod(a1[2], p1), Mod(a2[2], p2), Mod(random(c), c)]));
  emit("two3", 0, 0, B1, N, A, X, [p1, p2], [r1[4], r2[4]]);
  N = p1 * p2;
  A = lift(chinese(Mod(a1[1], p1), Mod(a2[1], p2)));
  X = lift(chinese(Mod(a1[2], p1), Mod(a2[2], p2)));
  emit("two2", 0, 0, B1, N, A, X, [p1, p2], [r1[4], r2[4]]);
}
for (i = 1, 40, two(16, 18, 5000, 5*10^6));
for (i = 1, 40, two(18, 20, 10^4, 10^8));
for (i = 1, 30, two(20, 22, 2*10^4, 10^9));
quit;
