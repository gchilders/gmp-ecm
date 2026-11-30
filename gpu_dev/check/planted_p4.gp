\\ planted_p4.gp -- CPU reference search for find_planted.py with PARAM=4:
\\ the order of the -param 4 starting point mod a prime p, from the curve
\\ formulas of edwards.c (gpu_dev/curves/t6_check.gp checks them against
\\ Starfish Thm 5.4) and PARI's point counting.
\\ p4scan(p, B1, B2, k0, n): for k = k0 .. k0+n-1 prints "k 1" if the order
\\ of the point divides s(B1) (stage 1 finds p), "k 2 q" if it is q times
\\ such a number for one prime B1 < q <= B2 (stage 2 finds p), else
\\ nothing.  Run: echo "p4scan(p,B1,B2,k0,n)" | gp -q planted_p4.gp
default(parisizemax, 2^30);
Es = ellinit([-2495232, 1170284544]);
Qs = [1680, 41472];
p4mont(x, y) = { my(s = (3408 - x)/(x + 48));
  [(4*s - s^2 + 5)^3*(3*(s^2-5) + 4*s)/(16*s*(s^2-5)^3) - 2, (s^2-5)^3/(4*s)^3]; }
\\ s(B1) contains l^e for l^e <= B1
ins(o, B1) = { my(f = factor(o)); for (i = 1, #f~, if (f[i,1]^f[i,2] > B1, return (0))); 1; }
p4scan(p, B1, B2, k0, n) = {
  my(E = ellinit(Es, p), P = ellmul(E, Qs, k0));
  for (k = k0, k0 + n - 1,
    if (k > k0, P = elladd(E, P, Qs));
    if (#P < 2, next);
    iferr(my(c = p4mont(P[1], P[2]), A = c[1], u0 = c[2], B = u0^3 + A*u0^2 + u0,
             M = ellinit([0, A*B, 0, B^2, 0], p), o = ellorder(M, [B*u0, B^2], ellcard(M)));
      if (ins(o, B1), print(k, " 1"),
        my(f = factor(o), q = f[#f~, 1]);
        if (q > B1 && q <= B2 && f[#f~, 2] == 1 && ins(o / q, B1), print(k, " 2 ", q))),
      err, next));
}
