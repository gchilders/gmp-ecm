\\ families.gp -- curve families for the ECM smoothness study (gpu_dev/curves).
\\
\\ Every family is a function fam_X(p, k) returning the Weierstrass
\\ coefficients [a1,a2,a3,a4,a6] of a curve whose group order mod p is that
\\ of the family member with index k (k = sigma, a multiple of a point on a
\\ rank-1 auxiliary curve, or a rational parameter, as the source does).
\\ p = 0 gives the same curve over Q (used for elltors checks).
\\ Sources and formulas: see REPORT.md, section "Generators".
\\
\\ Conventions:
\\  Montgomery  B y^2 = x^3 + A x^2 + x  ->  Y^2 = X^3 + A B X^2 + B^2 X
\\              (X = B x, Y = B^2 y), same group.
\\  twisted Edwards a x^2 + y^2 = 1 + d x^2 y^2  ->  Montgomery
\\              A = 2(a+d)/(a-d), B = 4/(a-d)   (Bernstein et al. 2008,
\\              "Twisted Edwards curves", Thm 3.2), same group.
\\  A Montgomery curve given by (A, x0) is the twist on which x0 lies:
\\              B = x0^3 + A x0^2 + x0 (up to squares), as GMP-ECM does.

F(p, x) = if (p, Mod(x, p), x);
mont2w(A, B) = [0, A*B, 0, B^2, 0];
mont_x0(A, x0) = mont2w(A, x0^3 + A*x0^2 + x0);
ted2w(a, d) = mont2w(2*(a+d)/(a-d), 4/(a-d));
auxE(p, c) = if (p, ellinit(c, p), ellinit(c));
\\ k*P on an auxiliary curve; error if it is the point at infinity
auxmul(p, c, P, k) = { my(E = auxE(p, c), Q = ellmul(E, P, k));
  if (#Q < 2, error("aux point at infinity")); Q; }

\\ Suyama's parametrization (GMP-ECM param 0, parametrizations.c
\\ get_curve_from_param0): u = s^2-5, v = 4s, x0 = u^3/v^3,
\\ A = (v-u)^3 (3u+v) / (4 u^3 v) - 2.
suyama(s) = { my(u = s^2 - 5, v = 4*s);
  [(v-u)^3*(3*u+v)/(4*u^3*v) - 2, u^3/v^3]; }
suyama_w(s) = my(r = suyama(s)); mont_x0(r[1], r[2]);

\\ ---- (0) GMP-ECM references ------------------------------------------------
A_P0(p, k) = suyama(F(p, k));
fam_P0(p, k) = my(r = A_P0(p, k)); mont_x0(r[1], r[2]);
\\ param 1: d = sigma^2 / 2^64, A = 4d - 2, x0 = 2
A_P1(p, k) = my(d = F(p, k)^2 / F(p, 2)^64); [4*d - 2, F(p, 2)];
fam_P1(p, k) = my(r = A_P1(p, k)); mont_x0(r[1], r[2]);
\\ param 3: d = sigma / 2^32, A = 4d - 2, x0 = 2
A_P3(p, k) = my(d = F(p, k) / F(p, 2)^32); [4*d - 2, F(p, 2)];
fam_P3(p, k) = my(r = A_P3(p, k)); mont_x0(r[1], r[2]);
\\ param 2: (x,y) = sigma*(-3,3) on y^2 = x^3 + 36, x3 = (3x+y+6)/(2(y-3)),
\\ A = -(3 x3^4 + 6 x3^2 - 1)/(4 x3^3), x0 = 2
A_P2(p, k) = { my(Q = auxmul(p, [0,0,0,0,36], [-3,3], k), x = Q[1], y = Q[2],
    x3 = (3*x + y + 6)/(2*(y - 3)));
  [-(3*x3^4 + 6*x3^2 - 1)/(4*x3^3), F(p, 2)]; }
fam_P2(p, k) = my(r = A_P2(p, k)); mont_x0(r[1], r[2]);

\\ ---- (1) Edwards a = 1, Z/12: Montgomery's family in Edwards form ---------
\\ Bernstein-Birkner-Lange-Peters, "ECM using Edwards curves" (Math. Comp.
\\ 2013; eecm-20111008.pdf), Thm 7.8: (s,t) on T^2 = S^3 - 12 S (rank 1,
\\ non-torsion Q = (-2,-4)), d = -(s-2)^3 (s+6)^3 (s^2-12s-12)/(1024 s^2 t^2)
fam_E12(p, k) = { my(Q = auxmul(p, [0,0,0,-12,0], [-2,-4], k), s = Q[1], t = Q[2]);
  ted2w(F(p, 1), -(s-2)^3*(s+6)^3*(s^2-12*s-12)/(1024*s^2*t^2)); }

\\ ---- (2) Edwards a = 1, Z/2 x Z/8: Atkin-Morain family in Edwards form -----
\\ same paper, Thm 7.3: (s,t) on T^2 = S^3 - 8S - 32, multiples of (12,40);
\\ alpha = 1/((t+25)/(s-9) + 1), beta = 2 alpha (4 alpha+1)/(8 alpha^2 - 1),
\\ x8 = 2 beta - 1, d = (2 x8^2 - 1)/x8^4
fam_E2x8(p, k) = { my(Q = auxmul(p, [0,0,0,-8,-32], [12,40], k), s = Q[1], t = Q[2],
    al = 1/((t + 25)/(s - 9) + 1), be = 2*al*(4*al + 1)/(8*al^2 - 1), x8 = 2*be - 1);
  ted2w(F(p, 1), (2*x8^2 - 1)/x8^4); }

\\ ---- (3) twisted Edwards a = -1 ---------------------------------------------
\\ Z/2 x Z/4 (d = -e^4): Bernstein-Birkner-Lange, "Starfish on strike"
\\ (Latincrypt 2010; a1ecm-20100614.pdf), Thm 3.3: (u,v) on
\\ V^2 = U^3 - 11664 U/25, multiples of (36, -864/5),
\\ e = (270u + 25v + 1944)/(30u - 25v + 1944)
fam_T2x4(p, k) = { my(Q = auxmul(p, [0,0,0,-11664/25,0], [36,-864/5], k), u = Q[1], v = Q[2],
    e = (270*u + 25*v + 1944)/(30*u - 25*v + 1944));
  ted2w(F(p, -1), -e^4); }
\\ subfamily e = g^2 (Barbulescu-Bos-Bouvier-Kleinjung-Montgomery,
\\ arXiv:1202.4285, Thm 3.7 + Cor 3.8): (x,y) on y^2 = x^3 - 36x (rank 1,
\\ (-3,9)), t = (x+6)/(x-6), e = 3(t^2-1)/(8t)
fam_T2x4g2(p, k) = { my(Q = auxmul(p, [0,0,0,-36,0], [-3,9], k), t = (Q[1] + 6)/(Q[1] - 6));
  ted2w(F(p, -1), -(3*(t^2 - 1)/(8*t))^4); }
\\ subfamilies of BBBKM Table 3 parametrized by a rational g (rank-0 condition
\\ for a point: no infinite family with explicit points; k encodes g = i/j)
gofk(p, k) = F(p, k[1]) / F(p, k[2]);
fam_T2x4h(p, k) = my(g = gofk(p, k)); ted2w(F(p, -1), -((g - 1/g)/2)^4);   \\ e = (g-1/g)/2
fam_T2x4q(p, k) = my(g = gofk(p, k)); ted2w(F(p, -1), -(g^2/2)^4);         \\ e = g^2/2
fam_T2x4r(p, k) = my(g = gofk(p, k)); ted2w(F(p, -1), -((2*g^2+2*g+1)/(2*g+1))^4); \\ e = (2g^2+2g+1)/(2g+1)
fam_T2x4e(p, k) = my(g = gofk(p, k)); ted2w(F(p, -1), -g^4);               \\ generic e (rational)
\\ Z/6, a = -1 (Starfish Thm 5.4): (u,v) on
\\ V^2 = U^3 - U^2/2304 - 5U/221184 + 1/28311552, multiples of (1/192, 1/4608);
\\ sigma = (1-96u)/(96u), r = v/u^2, al = sigma^2 - 5, be = 4 sigma,
\\ d = (be+al)^3 (be - 3al)/(r (be-al))^2
fam_T6(p, k) = { my(Q = auxmul(p, [0,-1/2304,0,-5/221184,1/28311552], [1/192,1/4608], k),
    u = Q[1], v = Q[2], s = (1 - 96*u)/(96*u), r = v/u^2, al = s^2 - 5, be = 4*s);
  ted2w(F(p, -1), (be + al)^3*(be - 3*al)/(r*(be - al))^2); }
\\ Z/8, a = -1 (Starfish Thm 4.4): (r,s) on S^2 = R^3 + 48R, multiples of
\\ (4,-16); u = 2r/s, d = 16u^4/(4u^4 - 1)^2
fam_T8(p, k) = { my(Q = auxmul(p, [0,0,0,48,0], [4,-16], k), u = 2*Q[1]/Q[2]);
  ted2w(F(p, -1), 16*u^4/(4*u^4 - 1)^2); }

\\ ---- (4) Montgomery-form candidates for the existing ladder ---------------
\\ Suyama-11 (BBBKM Sec. 3.5.1): (u,v) on v^2 = u^3 - u^2 - 120u + 432,
\\ k*P + eps*P2 with P = (-6,30), P2 = (-12,0); sigma = 120/(u-24) + 5
\\ (sigma = 11 is P + P2).  k = [k0, eps].
fam_S11(p, k) = { my(c = [0,-1,0,-120,432], E = auxE(p, c), Q = ellmul(E, [-6,30], k[1]));
  if (k[2], Q = elladd(E, Q, [-12,0]));
  if (#Q < 2, error("aux point at infinity"));
  suyama_w(120/(Q[1] - 24) + 5); }
\\ Suyama-9/4 (BBBKM Sec. 3.5.3): (u,v) on v^2 = u^3 - 5u, multiples of
\\ (-1,2); sigma = u   (sigma = 9/4 is 2*(-1,2))
fam_S94(p, k) = my(Q = auxmul(p, [0,0,0,-5,0], [-1,2], k)); suyama_w(Q[1]);
\\ Montgomery forms of E12 / T2x4 are the same curves (birational): their
\\ group orders are those of fam_E12 / fam_T2x4; only the ladder cost differs.

FAMS = ["P0","P1","P2","P3","E12","E2x8","T2x4","T2x4g2","T2x4h","T6","T8","S11","S94"];
FAMS_A_EXTRA = ["T2x4q","T2x4r","T2x4e"];
\\ claimed rational torsion structure (elltors cyc) and divisor of #E(F_p)
{TORS = Map(["P0",[6]; "P1",[2]; "P2",[6]; "P3",[2]; "E12",[12]; "E2x8",[8,2];
  "T2x4",[4,2]; "T2x4g2",[4,2]; "T2x4h",[4,2]; "T2x4q",[4,2]; "T2x4r",[4,2]; "T2x4e",[4,2];
  "T6",[6]; "T8",[8]; "S11",[6]; "S94",[6]]);}
{DIV = Map(["P0",12; "P1",4; "P2",12; "P3",4; "E12",12; "E2x8",16;
  "T2x4",8; "T2x4g2",8; "T2x4h",16; "T2x4q",8; "T2x4r",8; "T2x4e",8;
  "T6",12; "T8",8; "S11",12; "S94",12]);}

\\ random family index (k) as the source draws it
famk(f) = {
  if (f == "P0", return (6 + random(2^32 - 6)));
  if (f == "P1" || f == "P3", return (1 + random(2^32 - 1)));
  if (f == "P2", return (2 + random(2^64 - 2)));
  if (f == "S11", return ([2 + random(2^32 - 2), random(2)]));
  if (f == "T2x4h" || f == "T2x4q" || f == "T2x4r" || f == "T2x4e",
    my(i, j); until (gcd(i, j) == 1 && abs(i) != abs(j) && i,
      i = random(2^17) - 2^16; j = 1 + random(2^16)); return ([i, j]));
  2 + random(2^32 - 2);
}
famfun(f) = eval(Str("fam_", f));
