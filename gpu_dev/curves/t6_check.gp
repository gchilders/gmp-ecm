\\ t6_check.gp -- the -param 4 curves (edwards.c) against Starfish Thm 5.4 as
\\ families.gp's fam_T6 builds them.
\\
\\   gp -q t6_check.gp                    : symbolic and over-Q checks
\\   gp -q t6_vectors.gp (written by t6_vectors() below, see edw_curve_test.c)
\\
\\ 1. Symbolic: with sigma = s and r^2 = cubic(u)/u^4 (u = 1/(96(s+1)), the
\\    rank-1 curve of the theorem), the theorem's
\\    d = (beta+alpha)^3 (beta-3alpha)/(r (beta-alpha))^2 is the rational
\\    function of s that edwards.c uses, A = 2(a+d)/(a-d) (a = -1) is
\\    Suyama's A for sigma = s, and Suyama's x0 lies on the twist
\\    B = 4/(a-d) = -4/(1+d) with v0 = r g(s)/128.
\\ 2. Over Q, k = 2..120: k Q0 on the theorem's curve (fractional model, as
\\    fam_T6) and k Q on edwards.c's integral short model give the same s;
\\    d equals fam_T6's d; (x_E, y_E) lies on -x^2+y^2 = 1+dx^2y^2;
\\    y_E = (x0-1)/(x0+1); no k gives a degenerate sigma.
\\ 3. Group orders: for 200 random 40-bit primes and k, the Edwards curve
\\    (via its Montgomery form) and fam_T6 (families.gp) have the same
\\    order, divisible by 12, and the Edwards point's Montgomery u0 is a
\\    point of that curve.
\\ 4. t6_vectors(file, Ns, ks): reference values mod N computed in Q (small
\\    k) or over F_p (prime N, any k) from the fractional model, for
\\    edw_curve_test.c.

read("families.gp");

s = 'S;
u = 1/(96*(s+1));
cub = u^3 - u^2/2304 - 5*u/221184 + 1/28311552;
r2 = cub/u^4;
al = s^2-5; be = 4*s;
dthm = (be+al)^3*(be-3*al)/(r2*(be-al)^2);
dC = -(s-3)*(s-1)^3*(s+5)^3*(3*s+5)/((s-5)^3*(s+1)^3*(s+3)*(3*s-5));
if (dthm != dC, error("d"));
if (r2 != (s-5)*(s+1)*(s+3)*(3*s-5), error("r^2"));
Asuy = (be-al)^3*(3*al+be)/(4*al^3*be) - 2;
if (2*(1-dC)/(1+dC) != Asuy, error("A"));
x0s = al^3/be^3;
gs = (s-1)*(s+5)*(s^2+5)*al^3/((s-5)*s^4*(s+1)*(s+3)*(3*s-5));
if ((x0s^3 + Asuy*x0s^2 + x0s)/(-4/(1+dC)) != r2*gs^2/16384, error("v0"));
print("symbolic ok: d, r^2, A = Suyama(s), v0 = r g / 128");

\\ edwards.c's formulas for (x, y) on y^2 = x^3 - 2495232 x + 1170284544
Es = ellinit([-2495232, 1170284544]);
Qs = [1680, 41472];
t6c(x, y) = { my(s = (3408 - x)/(x + 48), r = 576*y/(x + 48)^2);
  [s, r,
   -(s-3)*(s-1)^3*(s+5)^3*(3*s+5)/((s-5)^3*(s+1)^3*(s+3)*(3*s-5)),
   2*s*r/((s-1)*(s+5)*(s^2+5)),
   (s-5)*(s+1)*(s^4+4*s^3+6*s^2-20*s+25)/((s-1)*(s+5)*(s^4-4*s^3+6*s^2+20*s+25)),
   (4*s - s^2 + 5)^3*(3*(s^2-5) + 4*s)/(16*s*(s^2-5)^3) - 2,
   (s^2-5)^3/(4*s)^3]; }
\\ the theorem's sigma, d from the fractional model (fam_T6's code)
t6thm(Q) = { my(uu = Q[1], v = Q[2], ss = (1-96*uu)/(96*uu), rr = v/uu^2,
    a = ss^2-5, b = 4*ss); [ss, (b + a)^3*(b - 3*a)/(rr*(b - a))^2]; }
Ef = ellinit([0,-1/2304,0,-5/221184,1/28311552]);
Qf = [1/192, 1/4608];
{
for (k = 2, 120,
  my(P = ellmul(Es, Qs, k), Pf = ellmul(Ef, Qf, k), c = t6c(P[1], P[2]),
     th = t6thm(Pf), d = c[3], xe = c[4], ye = c[5]);
  if (c[1] != th[1], error("sigma ", k));
  if (d != th[2], error("d vs theorem ", k));
  if (-xe^2 + ye^2 != 1 + d*xe^2*ye^2, error("not on curve ", k));
  if (ye != (c[7]-1)/(c[7]+1), error("y_E ", k));
  if (c[6] != 2*(1-d)/(1+d), error("A ", k));
  if (setsearch([0,1,-1,3,-3,5,-5,5/3,-5/3], c[1]), error("degenerate ", k));
);
print("over Q, k = 2..120: sigma and d = Thm 5.4, point on curve, A, y_E ok");
}
{
setrand(20261130);
for (j = 1, 200,
  my(p = randomprime([2^39, 2^40]), k = 2 + random(2^32 - 2), E = ellinit(Es, p),
     P = ellmul(E, Qs, k), c, ord, Mt);
  if (#P < 2, next);
  c = t6c(Mod(P[1],p), Mod(P[2],p));
  \\ Montgomery form of the Edwards curve, on the twist of u0
  Mt = ellinit(mont_x0(c[6], c[7]), p);
  ord = ellcard(Mt);
  if (ord != ellcard(ellinit(ted2w(Mod(-1,p), c[3]), p)), error("twist ", p));
  if (ord != ellcard(ellinit(fam_T6(p, k), p)), error("order vs fam_T6 ", p, " ", k));
  if (ord % 12, error("12 does not divide ", p));
);
print("200 primes: #E = fam_T6's, 12 | #E");
}

\\ 4. vectors: lines "N k d xE yE A u0" (decimal, mod N) or "N k fail"
t6_vectors(file, Ns, ks) = {
  for (i = 1, #Ns, my(N = Ns[i]);
    for (j = 1, #ks, my(k = ks[j], c, P);
      if (k <= 60,
        P = ellmul(Ef, Qf, k); my(th = t6thm(P), Pi = ellmul(Es, Qs, k)); c = t6c(Pi[1], Pi[2]);
        if (c[1] != th[1], error("vec sigma"));
        iferr(c = apply(z -> lift(Mod(numerator(z), N)/Mod(denominator(z), N)), c),
              E, write(file, N, " ", k, " fail"); next),
        if (!ispseudoprime(N), next);
        P = ellmul(ellinit(Ef, N), Qf, k);
        if (#P < 2, write(file, N, " ", k, " fail"); next);
        my(uu = P[1]);
        iferr(my(X = 9216*uu, Y = 884736*P[2]); c = apply(lift, t6c(36*X - 48, 216*Y)),
              E, write(file, N, " ", k, " fail"); next));
      write(file, N, " ", k, " ", c[3], " ", c[4], " ", c[5], " ", c[6], " ", c[7])));
}
