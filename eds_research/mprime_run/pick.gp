\\ cofactors of 2^n-1 (n prime) after removing factors < 10^8: about 200 and
\\ 300 digits, composite, at least 97% of the digits of 2^n-1
default(parisizemax, 2^30);
forprime(n=661, 701, x=2^n-1; F=factor(x, 10^8); c=F[#F~,1]; if(!ispseudoprime(c) && #digits(c) >= 0.97*#digits(x), print(n, " ", #digits(x), " ", #digits(c), " ", x/c)));
forprime(n=991, 1031, x=2^n-1; F=factor(x, 10^8); c=F[#F~,1]; if(!ispseudoprime(c) && #digits(c) >= 0.97*#digits(x), print(n, " ", #digits(x), " ", #digits(c), " ", x/c)));
quit;
