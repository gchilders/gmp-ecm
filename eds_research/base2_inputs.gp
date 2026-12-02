\\ base2_inputs.gp: inputs N | 2^n +- 1 for which mpmod uses its base-2
\\ reduction (size(2^n+-1) <= 1.4 size(N)), N = p * (all prime factors of
\\ more than 24 digits), p prime of 15-24 digits: the only factor ECM can
\\ find at these bounds is p.  Prints "n s p N".  Run: gp -q -f base2_inputs.gp
default(parisizemax, 2^30);
for(n=160,260, foreach([1,-1], s, x=2^n+s; F=factor(x); P=F[,1]; big=1; for(i=1,#P, if(#digits(P[i])>24, big=big*P[i]^F[i,2])); for(i=1,#P, d=#digits(P[i]); if(d>=15 && d<=24 && F[i,2]==1, N=P[i]*big; if(log(x)/log(N) <= 1.39, print(n," ",s," ",P[i]," ",N))))));
quit;
